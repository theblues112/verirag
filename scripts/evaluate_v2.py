import argparse
import json
import os
import platform
from pathlib import Path
from collections import defaultdict
from tempfile import TemporaryDirectory

from dotenv import load_dotenv

from src.evaluation.metrics import classification, latency, mean, retrieval_metrics
from src.pipeline import NLI_MODEL, Pipeline
from src.retrieval.ranking import search
from src.schemas import MODES, AskRequest
from src.storage import ROOT, RESULTS, digest
from src.verification import verify
from src.verification.nli import MultilingualNLI


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--fixture", type=Path, default=ROOT / "data/benchmarks/v2-smoke.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "v2.json")
    parser.add_argument("--reuse-retrieval", type=Path)
    args = parser.parse_args()
    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    records = fixture["cases"]
    replay = json.loads(args.reuse_retrieval.read_bytes()) if args.reuse_retrieval else None
    if replay and (replay["metadata"]["benchmark_sha256"] != digest(raw) or replay["metadata"]["sparse_only"]):
        raise ValueError("Replay requires a full retrieval run over the identical frozen benchmark")
    RESULTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as temporary:
        pipeline = Pipeline(f"{temporary}/store.sqlite3", enabled=not args.sparse_only and replay is None)
        if replay:
            pipeline.nli = MultilingualNLI(os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL), os.getenv("VERIRAG_NLI_REVISION"))
        store = pipeline.store
        collection = store.create("Evaluation", digest(raw)[:32])["collection_id"]
        identities = store.put_many(collection, [
            (f"source-{i}.txt", "text/plain", record["text"].encode(), f"fixture-{i:03}")
            for i, record in enumerate(records)])
        snap = store.snapshot(collection)
        chunks = {item.chunk_id: item for item in snap[0]}
        gold = {item.document_id: item.chunk_id for item in chunks.values()}
        cases, metrics, failures = [], {}, []
        modes = ("sparse",) if args.sparse_only else MODES
        retrieval_modes = (*modes, "sparse_paired_variants")
        if replay:
            cases = [row for row in replay["cases"] if row["experiment"] in retrieval_modes]
            metrics = {name: replay["metrics"][name] for name in retrieval_modes}
            failures = [row for row in replay["failures"] if row["id"].split(":", 1)[0] in retrieval_modes]
        for experiment in (() if replay else retrieval_modes):
            mode = "sparse" if experiment == "sparse_paired_variants" else experiment
            groups = defaultdict(list)
            stages = defaultdict(list)
            for record, doc in zip(records, identities):
                for lang, query in record["queries"].items():
                    class PairedVariants:
                        def translate(self, _):
                            return [text for key, text in record["queries"].items() if key != lang and key != "mixed"]

                    expanded = experiment == "sparse_paired_variants"
                    result = search(snap, pipeline.models, query, mode, 5,
                                    expansion="translation" if expanded else "off",
                                    provider=PairedVariants() if expanded else None)
                    ranked = [hit["chunk_id"] for hit in result["results"]]
                    target = gold[doc["document_id"]]
                    scores = retrieval_metrics(ranked, {target}, 5)
                    pair = f"{lang} → {record['language']}"
                    for group in ("all", pair, record["domain"]):
                        groups[group].append(scores)
                    for name, value in result["timing_ms"].items():
                        stages[name].append(value)
                    cases.append({"id": f"{record['domain']}-{lang}", "experiment": experiment, "query": query,
                                  "gold": target, "ranked": ranked, "pair": pair, "timing_ms": result["timing_ms"]})
                    if ranked[0] != target:
                        failures.append({"id": f"{experiment}:{record['domain']}-{lang}", "reason": "Top result missed gold"})
            metrics[experiment] = {group: {**{key: mean([row[key] for row in values]) for key in values[0]},
                                     "count": len(values)} for group, values in groups.items()}
            metrics[experiment]["latency"] = {f"{name}_{stat}_ms": score for name, values in stages.items()
                                        for stat, score in latency(values).items()}
            print(f"Measured {experiment}", flush=True)
        claim_cases = [(record["text"], gold[doc["document_id"]], "SUPPORTED") for record, doc in zip(records, identities)]
        claim_cases += [(record["text"], gold[identities[(i+1) % len(records)]["document_id"]], "INSUFFICIENT")
                        for i, record in enumerate(records)]
        claim_cases += [(record["text"], None, "INSUFFICIENT") for record in records]
        for strategy in ("none", "integrity", "rules", "nli", "combined"):
            if strategy == "nli" and pipeline.nli is None:
                continue
            pairs, latencies = [], []
            from time import perf_counter
            for claim, evidence, expected in claim_cases:
                start = perf_counter()
                result = verify(claim, [evidence] if evidence else [], chunks, chunks.values(), pipeline.nli,
                                threshold=pipeline.threshold, strategy=strategy)
                latencies.append((perf_counter() - start) * 1000)
                pairs.append((expected, result["status"]))
                cases.append({"experiment": strategy, "claim": claim, "gold": expected, "result": result})
            accepted = [gold for gold, observed in pairs if observed == "SUPPORTED"]
            correct = accepted.count("SUPPORTED")
            metrics[f"verification_{strategy}"] = {"all": classification(pairs) | {
                "precision": correct / len(accepted) if accepted else None, "completeness": correct / len(pairs),
                "unsupported_rate": 1 - correct / len(accepted) if accepted else None}, "latency": latency(latencies)}
        if getattr(pipeline.provider, "name", None) == "mock":
            answers, abstentions, times = [], [], []
            questions = [(query, record["answer"]) for record in records for query in record["queries"].values()]
            questions.extend((query, None) for query in fixture.get("unanswerable", []))
            for query, answer in questions:
                result = pipeline.ask(AskRequest(collection_id=collection, question=query, mode="sparse"))
                times.append(result["timing_ms"]["total"])
                if answer is None:
                    abstentions.append(int(result["status"] == "abstained"))
                else:
                    answers.append(int(result["status"] == "supported" and answer.casefold() in result["answer"].casefold()))
                cases.append({"experiment": "mock_answer", "query": query, "gold": answer, "result": result})
            metrics["mock_answer"] = {"all": {"literal_answer_completeness": mean(answers),
                                             "unanswerable_abstention": mean(abstentions)},
                                      "latency": latency(times)}
        output = {"status": "complete", "scope": args.fixture.name, "metrics": metrics,
                  "cases": cases, "failures": failures, "metadata": {"benchmark_sha256": digest(raw),
                  "corpus_hashes": [record["sha256"] for record in identities],
                  "embedding": replay["metadata"]["embedding"] if replay else pipeline.models.signature,
                  "nli": getattr(pipeline.nli, "revision", None), "nli_threshold": pipeline.threshold,
                  "retrieval_replayed": bool(replay),
                  "rerank_depth": replay["metadata"]["rerank_depth"] if replay else pipeline.models.depth,
                  "python": platform.python_version(), "platform": platform.platform(),
                  "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "sparse_only": args.sparse_only,
                  "expansion": "Offline authored paired variants. Provider translation latency is excluded."}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = args.output.with_suffix(".json.tmp")
        temporary_output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_output.replace(args.output)
        print(f"Saved {len(cases)} cases")


if __name__ == "__main__":
    main()
