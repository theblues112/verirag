import os
import platform
import re
from collections import defaultdict
from importlib.metadata import version
from time import perf_counter

from src.evaluation.metrics import classification, latency, mean, retrieval_metrics
from examples.curriculum.pipeline import Pipeline
from examples.curriculum.retrieval import Unavailable, elapsed
from examples.curriculum.schemas import MODES
from examples.curriculum.storage import dump, read, rows, sha256

STRATEGIES = ("none", "integrity", "nli", "rules", "combined")


def physical_memory():
    if os.name == "nt":
        import ctypes

        # MEMORYSTATUSEX begins with two DWORDs followed by seven ULONGLONGs.
        fields = (ctypes.c_ulonglong * 8)()
        fields[0] = ctypes.sizeof(fields)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(fields)):
            return fields[1]
    elif hasattr(os, "sysconf"):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return None


def gold_answer_match(case, result):
    if case["type"] == "conflict":
        return int(result["status"] == "conflicting" or
                   any(claim["status"] == "conflicting" for claim in result["claims"]))
    text = " ".join(claim["text"] for claim in result["claims"] if claim["status"] == "supported").casefold()
    reference = case["gold_answer"].casefold()
    if case["type"] == "numeric":
        terms = re.findall(r"\d+(?:\.\d+)?", reference)
        actual = re.findall(r"(?<!\w)\d+(?:\.\d+)?(?!\w)", text)
        units = {"credits": r"\bcredits?\b|tín chỉ", "hours": r"\bhours?\b|giờ",
                 "trips": r"\btrips?\b|chuyến", "years": r"\byears?\b|năm"}
        return int(all(term in actual for term in terms) and all(
            re.search(pattern, text) for label, pattern in units.items() if label in reference))
    return int(reference in text)


def evaluate(service, benchmark, output, split, repetitions=1, sparse_only=False, baseline=None):
    import torch

    frozen = read(benchmark / "manifest.json")
    if frozen["corpus_sha256"] != service.manifest["pdf_sha256"]:
        raise ValueError("Benchmark was frozen against a different curriculum PDF")
    for name, digest in frozen["files"].items():
        if sha256(benchmark / name) != digest:
            raise ValueError(f"Frozen benchmark checksum mismatch: {name}")
    questions = [row for row in rows(benchmark / "questions.jsonl") if row["split"] == split]
    labels = [row for row in rows(benchmark / "verification.jsonl") if row["split"] == split]
    if not questions or not labels:
        raise ValueError("Both benchmarks must contain cases in the requested split")
    for case in questions + labels:
        ids = case.get("gold_evidence_ids", case.get("evidence_ids", []))
        if any(cid not in service.chunks for cid in ids):
            raise ValueError(f"Frozen evidence for {case['id']} is missing from the corpus")
    if not sparse_only and service.verifier.nli is None:
        raise Unavailable(f"NLI required for full evaluation: {service.nli_error}")
    metrics, cases, failures = {}, [], []
    modes = ("sparse",) if sparse_only else MODES
    answer_mode = modes[-1]
    initial_hits = {}
    search_runs = [(mode, service, mode, True) for mode in modes]
    search_runs.append(("sparse_original", service, "sparse", False))
    if baseline is not None:
        search_runs.extend((f"{name}_pages_{mode}", active, mode, True)
                           for name, active in (("baseline", baseline), ("structured", service))
                           for mode in modes)
    for name, active, mode, expand in search_runs:
        active.retriever.search(questions[0]["question"], mode, expand=expand)
        values, stages = defaultdict(list), defaultdict(list)
        for case in questions:
            times = []
            for _ in range(repetitions):
                result = active.retriever.search(case["question"], mode, top_k=20, expand=expand)
                times.append(result["timing_ms"])
                for stage, duration in result["timing_ms"].items():
                    stages[stage].append(duration)
            ranked = [hit["chunk_id"] for hit in result["results"]]
            if name == answer_mode:
                initial_hits[case["id"]] = result
            scores = {}
            if case["gold_evidence_ids"]:
                if "_pages_" in name:
                    found = list(dict.fromkeys(active.chunks[cid].page_start for cid in ranked[:5]))
                    gold = set(case["gold_pages"])
                else:
                    found = ranked
                    gold = set(case["gold_evidence_ids"])
                scores = retrieval_metrics(found, gold, 5)
                for group in ("all", case["language"]):
                    values[group].append(scores)
                if not scores["hit"]:
                    failures.append({"id": case["id"], "experiment": name, "reason": "No gold evidence in top five"})
            cases.append({"experiment": name, "id": case["id"], "ranked": ranked, "scores": scores, "timings": times})
        metrics[name] = {group: {**{metric: mean([row[metric] for row in records]) for metric in records[0]},
                                 "count": len(records)} for group, records in values.items()}
        metrics[name]["latency"] = {f"{stage}_{stat}_ms": value for stage, durations in stages.items()
                                    for stat, value in latency(durations).items()}

    strategies = tuple(item for item in STRATEGIES if service.verifier.nli is not None or item != "nli")
    if service.verifier.nli is not None:
        first = labels[0]
        service.verifier.verify(first["claim"], first["evidence_ids"], strategy="nli")
    for strategy in strategies:
        groups = defaultdict(list)
        durations = []
        for case in labels:
            for _ in range(repetitions):
                start = perf_counter()
                result = service.verifier.verify(case["claim"], case["evidence_ids"], strategy=strategy)
                durations.append(elapsed(start))
            pair = case["status"], result.status
            for group in ("all", case["type"], f"language_{case['language']}"):
                groups[group].append(pair)
            cases.append({"experiment": f"verification_{strategy}", "id": case["id"],
                          "expected": case["status"], "decision": result.model_dump()})
            if strategy == "combined" and pair[0] != pair[1]:
                failures.append({"id": case["id"], "experiment": strategy, "reason": f"Expected {pair[0]}, got {pair[1]}"})
        metrics[f"verification_{strategy}"] = {group: classification(pairs) for group, pairs in groups.items()}
        metrics[f"verification_{strategy}"]["latency"] = latency(durations)

    if service.provider is not None:
        service.ask(questions[0]["question"], None, answer_mode, initial_hits=initial_hits[questions[0]["id"]])
        answer_stages, draft_metrics = defaultdict(list), defaultdict(list)
        answered, unanswerable, coverage, complete = [], [], [], []
        for case in questions:
            result = service.ask(case["question"], None, answer_mode, include_draft=True,
                                 initial_hits=initial_hits[case["id"]])
            for stage, duration in result["timing_ms"].items():
                answer_stages[stage].append(duration)
            drafts = result.pop("drafts")
            original = drafts[0]["claims"]
            if case["answerable"]:
                answered.append(int(result["status"] == "supported"))
                coverage.append(int(result["status"] in {"supported", "partial", "conflicting"}))
                complete.append(gold_answer_match(case, result))
            else:
                unanswerable.append(int(result["status"] == "abstained"))
            gold_ids = set(case["gold_evidence_ids"])
            # Gold QA IDs independently identify source relevance. These proxies
            # do not judge whether generated wording is semantically correct.
            for strategy in strategies:
                kept = [claim for claim in original if service.verifier.verify(
                    claim["text"], claim["evidence_ids"], strategy=strategy).status == "SUPPORTED"]
                cited = [cid for claim in kept for cid in claim["evidence_ids"]]
                draft_metrics[strategy].append((len(original), len(kept),
                    sum(cid in gold_ids for cid in cited), len(cited),
                    sum(any(cid in gold_ids for cid in claim["evidence_ids"]) for claim in kept)))
            cases.append({"experiment": "answer", "id": case["id"], "result": result,
                          "cached_drafts": drafts, "gold_answer": case["gold_answer"]})
            if case["answerable"] and result["status"] != "supported":
                failures.append({"id": case["id"], "experiment": "answer", "reason": result["status"]})
        metrics["answer"] = {"all": {"answerable_support_rate": mean(answered),
                                      "answerable_response_rate": mean(coverage),
                                      "gold_answer_match_proxy": mean(complete),
                                      "unanswerable_abstention": mean(unanswerable)},
                             "latency": {f"{stage}_{stat}_ms": value for stage, durations in answer_stages.items()
                                         for stat, value in latency(durations).items()}}
        for strategy, counts in draft_metrics.items():
            original, kept, gold_pairs, pairs, adequate = map(sum, zip(*counts))
            metrics[f"verification_{strategy}"]["cached_draft"] = {
                "gold_source_precision_proxy": gold_pairs / pairs if pairs else None,
                "gold_source_claim_completeness_proxy": adequate / original if original else None,
                "retained_claim_rate": kept / original if original else None,
                "draft_claims": original,
            }

    # Independent evidence-pair labels give exact citation precision on the
    # labelled singleton pairs. Conflict and multi-passage cases remain in F1.
    singleton = {case["id"]: case["status"] for case in labels if len(case["evidence_ids"]) == 1}
    for strategy in strategies:
        predicted = [case for case in cases if case["experiment"] == f"verification_{strategy}" and case["id"] in singleton]
        accepted = [case for case in predicted if case["decision"]["status"] == "SUPPORTED"]
        good = sum(singleton[case["id"]] == "SUPPORTED" for case in accepted)
        supported = sum(status == "SUPPORTED" for status in singleton.values())
        metrics[f"verification_{strategy}"]["labelled_citations"] = {
            "citation_precision": good / len(accepted) if accepted else None,
            "citation_completeness": good / len(predicted) if predicted else None,
            "supported_pair_recall": good / supported if supported else None,
            "unsupported_claim_rate": 1 - good / len(accepted) if accepted else None,
        }
    reranker = service.retriever.reranker
    rerank_config = getattr(getattr(reranker, "model", None), "config", None)
    hardware = {"platform": platform.platform(), "python": platform.python_version(),
                "cpu": os.getenv("PROCESSOR_IDENTIFIER") or platform.processor(), "cores": os.cpu_count(),
                "torch": version("torch"), "cuda_available": torch.cuda.is_available(),
                "torch_threads": torch.get_num_threads(), "ram_bytes": physical_memory(),
                "embedding_device": str(getattr(service.retriever.encoder, "device", "unavailable"))}
    metadata = {"split": split, "repetitions": repetitions, "answer_repetitions": 1, "sparse_only": sparse_only,
                "corpus_sha256": service.manifest["pdf_sha256"], "corpus_files": service.manifest["files"],
                "benchmark_sha256": sha256(benchmark / "manifest.json"),
                "dense_index": service.retriever.index_metadata,
                "reranker": os.getenv("VERIRAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
                "reranker_revision": getattr(rerank_config, "_commit_hash", None), "rerank_depth": service.retriever.depth,
                "nli": service.nli_model, "nli_threshold": service.nli_threshold,
                "nli_revision": getattr(service.verifier.nli, "revision", None),
                "provider": getattr(service.provider, "name", None), "llm": getattr(service.provider, "model", None),
                "warmed": True, "hardware": hardware, "top_k": 5,
                "answer_latency": "Measured first retrieval plus measured generation, verification and any retry",
                "draft_cache": "First draft reused across verification strategies",
                "chunking_comparison": "Page-level overlap proxy for both chunking variants" if baseline else None}
    report = {"status": "complete", "metadata": metadata, "metrics": metrics, "failures": failures, "cases": cases}
    dump(output, report)
    return report
