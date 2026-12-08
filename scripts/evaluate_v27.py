"""Offline experiments on saved V2.6 development traces and fresh source excerpts."""
import argparse
import json
import os
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from scripts.ablate_v24 import CachedNLI, evidence, metrics
from scripts.audit_v26 import aggregate
from scripts.report_v26 import read
from src.evaluation.metrics import latency
from src.pipeline import MockProvider, Pipeline, plan_correction
from src.retrieval.ranking import search
from src.schemas import Draft
from src.verification import verify, verify_v25
from src.verification.alignment import explicit_names, mentions
from src.verification.facts import parse_fact

OUT = Path("results")
ROOT = Path("data/benchmarks")
REPRESENTATIVE = {11, 12, 16, 17, 22, 28, 29, 34, 42, 46, 47, 50}
SPLIT = re.compile(r"\s+(?:and|và|còn)\s+|;\s+", re.I)
MENTION = re.compile(r"(?P<number>\d+(?:[.,]\d+)?)\s*(?P<unit>%|tỷ đồng|tín chỉ|credits?|billion|kg|days?)", re.I)


def save(report):
    (OUT / "v27-offline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load():
    raw = (ROOT / "v26-test.json").read_bytes()
    digest = sha256(raw).hexdigest()
    config = read("configuration")
    if digest != config["fixture_sha256"] or digest != (ROOT / "v26-test.sha256").read_text().split()[0]:
        raise ValueError("Original V2.6 benchmark changed")
    frozen = json.loads(raw)
    manifest = json.loads((ROOT / "v26-manifest.json").read_bytes())
    docs = sorted(item["id"] for item in manifest if item["group"] not in frozen["dev_source_groups"])
    pipe = Pipeline(OUT / "v26-index.sqlite3", enabled=True, provider=MockProvider())
    snapshot = pipe.store.snapshot(digest[:32])
    if pipe.nli is None or pipe.threshold != .90 or config["index_manifest"] != snapshot[2]:
        raise ValueError("A verified V2.6 index and original NLI setting are required")
    return frozen, pipe, snapshot, docs


def replay(frozen, pipe, snapshot, docs, model):
    specs = {case["id"]: case for case in frozen["questions"]}
    recorded = read("live")["cases"]
    labels = read("live-labels")
    all_chunks = {item.chunk_id: item for item in snapshot[0] if item.document_id in docs}
    corpus = list(all_chunks.values())
    by_passage = {}
    for item in corpus:
        number = (item.source_locator["start"] + 1) // 2
        by_passage.setdefault(f"{item.document_id}:{number:03}", []).append(item)
    comparisons = []
    scored, orig_scored = [], []
    elapsed = []
    oracle = []
    extraction = []
    routing = {}
    requests = read("request-ledger")["ledger"]
    for source in recorded:
        if int(source["id"].split("-")[1]) not in REPRESENTATIVE:
            continue
        spec = specs[source["id"]]
        gold = {item.chunk_id: item for fact in spec["claims"] for pid in fact["evidence"]
                for item in by_passage.get(pid, [])}
        row = {"id": source["id"], "drafts": []}
        if "error" in source:
            row["error"] = source["error"]
        kept = {}
        by_first = []
        for draft in source["drafts"]:
            attempt = draft["attempt"]
            context = next(item["evidence"] for item in source["evidence"]
                           if item["operation"] == ("correction" if attempt else "generation"))
            allowed = {item["chunk_id"]: all_chunks[item["chunk_id"]] for item in context}
            trace = []
            previous = draft["trace"][-len(draft["draft"]["claims"]):] if draft["draft"]["claims"] else []
            for claim, old in zip(draft["draft"]["claims"], previous, strict=True):
                start = perf_counter()
                verdict = verify(claim["text"], claim["evidence_ids"], allowed, corpus, model, pipe.threshold,
                                 question=spec["question"])
                elapsed.append((perf_counter() - start) * 1000)
                item = verdict | {"text": claim["text"], "claim_id": claim["id"]}
                trace.append(item)
                if verdict["status"] == "SUPPORTED":
                    kept[claim["text"]] = item
                elif verdict["status"] in {"CONTRADICTED", "CONFLICTING"}:
                    kept.pop(claim["text"], None)
                comparisons.append({"id": row["id"], "attempt": attempt, "claim": claim["text"],
                                    "original_citations": claim["evidence_ids"], "before": old, "after": item})
                if not attempt and gold:
                    predicted = verify(claim["text"], list(gold), gold, corpus, model, pipe.threshold,
                                       question=spec["question"])
                    oracle.append({"id": row["id"], "claim": claim["text"], "observed": item["status"],
                                   "gold_only": predicted["status"], "gold_chunks": list(gold)})
            if not attempt:
                by_first = list(kept.values())
                parsed_draft = Draft.model_validate(draft["draft"])
                if any(item["status"] == "CONFLICTING" for item in trace):
                    routing[row["id"]] = "conflict"
                elif parsed_draft.missing or not trace or len(by_first) != len(trace):
                    routing[row["id"]] = plan_correction(parsed_draft, trace)
                else:
                    routing[row["id"]] = "complete"
            row["drafts"].append(draft | {"trace": trace})
        if row["drafts"]:
            row["verified_initial"] = by_first
            row["verified_with_correction"] = {"verified_claims": list(kept.values()),
                "status": "conflicting" if any(item["status"] == "CONFLICTING" for draft in row["drafts"]
                                                  for item in draft["trace"]) else "finished"}
        for cid, passage in gold.items():
            spans = [{"text": match[0], "start": match.start(), "end": match.end()} for match in
                     MENTION.finditer(passage.raw_text)]
            if not any(item["chunk_id"] == cid for item in extraction):
                extraction.append({"chunk_id": cid, "recognized_fact": parse_fact(passage.raw_text) is not None,
                                   "quantity_spans": spans})
        scored.append(row)
        orig_scored.append(source)
    before = aggregate(orig_scored, specs, labels)
    after = aggregate(scored, specs, labels)
    corrected, initial = (dict((row["id"], row) for row in before["case_metrics"][name])
                          for name in ("verified_with_correction", "verified_initial"))
    grouped = defaultdict(list)
    for cid, route in routing.items():
        calls = [item for item in requests if item["case"] == cid and item["operation"] == "correction"]
        grouped[route].append({"id": cid, "recorded_calls": calls,
                               "strict_gain": corrected[cid]["strict"] and not initial[cid]["strict"],
                               "strict_regression": initial[cid]["strict"] and not corrected[cid]["strict"]})
    return {"before": before, "after": after, "recorded_corrections_by_candidate_route": dict(grouped),
            "decisions": comparisons, "gold_evidence_oracle": oracle, "extraction": extraction,
            "diagnostic_verifier_latency_ms": latency(elapsed)}


def retrieval(frozen, pipe, snapshot, docs):
    old = {row["id"]: row for row in read("retrieval")["cases"] if row["mode"] == "dense"}
    rows = []
    for q in frozen["questions"]:
        if q["category"] not in {"cross_document", "conflict"}:
            continue
        gold = set(old[q["id"]]["gold"])
        start = perf_counter()
        def rank(query, k):
            hits = search(snapshot, pipe.models, query, "dense", k, document_ids=docs)["results"]
            return list(dict.fromkeys(f"{r['evidence']['document_id']}:{(r['evidence']['source_locator']['start']+1)//2:03}"
                                      for r in hits))
        deep = rank(q["question"], 20)
        ids = list(dict.fromkeys(item.rsplit(":", 1)[0] for item in deep))
        order = [next(item for item in deep if item.rsplit(":", 1)[0] == doc) for doc in ids]
        broad = order + [item for item in deep if item not in order]
        chunks = {f"{x.document_id}:{(x.source_locator['start']+1)//2:03}": x.raw_text for x in snapshot[0]}
        names = explicit_names(q["question"])
        anchored = sorted(deep, key=lambda item: -sum(mentions(name, chunks[item]) for name in names))
        parts = SPLIT.split(q["question"], maxsplit=1)
        decomposed = list(dict.fromkeys(item for choices in zip(*(rank(part, 5) for part in parts))
                                        for item in choices)) if len(parts) == 2 else deep
        modes = {"dense5_saved": old[q["id"]]["ranking"][:5], "dense10_saved": old[q["id"]]["ranking"],
                 "dense20": deep, "diverse5": broad[:5], "entity5": anchored[:5], "decomposed5": decomposed[:5]}
        rows.append({"id": q["id"], "gold": sorted(gold), "parts": parts, "modes": modes,
                     "complete": {key: gold <= set(ranked) for key, ranked in modes.items()},
                     "diagnostic_ms": (perf_counter() - start) * 1000})
    return {"cases": rows, "complete": {mode: sum(row["complete"][mode] for row in rows)
                                       for mode in rows[0]["modes"]}}


def fresh(model):
    raw = (ROOT / "v27-fresh.json").read_bytes()
    data = json.loads(raw)
    rows = []
    for case in data:
        chunks = [evidence(f"{case.get('context', '')}\n{text}".lstrip(), i)
                  for i, text in enumerate(case["sources"])]
        allowed = {item.chunk_id: item for item in chunks}
        ids = list(allowed)
        rows.append(case | {"predictions": {
            "baseline": verify_v25(case["claim"], ids, allowed, chunks, model)["status"],
            "candidate": verify(case["claim"], ids, allowed, chunks, model, question=case.get("question", ""))["status"],
        }})
    return {"cases": rows, "sha256": sha256(raw).hexdigest(),
            "metrics": {mode: metrics(rows, mode) for mode in ("baseline", "candidate")}}


def calibration(snapshot, model):
    dev = json.loads((ROOT / "v26-dev.json").read_bytes())
    corpus = {f"{item.document_id}:{(item.source_locator['start']+1)//2:03}": item.raw_text for item in snapshot[0]}
    records = [item["claims"][0] for item in dev["questions"] if item["language"] == "en" and item["claims"]]
    rows = []
    for record in records:
        pid = record["evidence"][0]
        # A known unrelated domain is a negative control, not a hard-negative proxy.
        distractor = "python-csv:008" if not pid.startswith("python-csv:") else "pho-mt:008"
        pairs = [(corpus[pid], record["claim"]), (corpus[distractor], record["claim"])]
        for source, supported, score in zip((pid, distractor), (True, False), model.score(pairs), strict=True):
            rows.append({"source": source, "claim": record["claim"], "reference_support": supported,
                         "entailment": score["entailment"]})
    decisions = {str(cutoff): {"true_support": sum(row["reference_support"] and row["entailment"] >= cutoff
                                                for row in rows),
                               "false_support": sum(not row["reference_support"] and row["entailment"] >= cutoff
                                                    for row in rows)}
                 for cutoff in (.85, .90, .95)}
    return {"pairs": rows, "score_sensitivity": decisions, "selected_threshold": .90}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-retrieval", action="store_true")
    args = parser.parse_args()
    previous = json.loads((OUT / "v27-offline.json").read_bytes()) if args.reuse_retrieval else {}
    if args.reuse_retrieval and "retrieval_development" not in previous:
        raise ValueError("No completed retrieval experiment to reuse")
    load_dotenv()
    os.environ["HF_HUB_OFFLINE"] = "1"
    fixture, pipe, snapshot, docs = load()
    model = CachedNLI(pipe.nli)
    report = {"paid_requests": 0, "baseline_commit": "d2ef7eb", "threshold": pipe.threshold,
              "fresh": fresh(model)}
    report["development_nli_calibration"] = calibration(snapshot, model)
    save(report)
    report["live_development_replay"] = replay(fixture, pipe, snapshot, docs, model)
    save(report)
    print("Completed fresh cases and saved-draft replay", flush=True)
    report["retrieval_development"] = previous.get("retrieval_development") or retrieval(fixture, pipe, snapshot, docs)
    save(report)
    print(report["retrieval_development"]["complete"], flush=True)


if __name__ == "__main__":
    main()
