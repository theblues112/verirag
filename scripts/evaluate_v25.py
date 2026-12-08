"""Replay saved V2.4 claims and evaluate fresh labeled cases without a provider."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from scripts.ablate_v24 import evidence, metrics
from scripts.report_v24 import read
from src.evaluation.metrics import latency
from src.pipeline import NLI_MODEL
from src.schemas import Evidence
from src.verification import baseline_verify, verify
from src.verification.nli import MultilingualNLI


def run_trial(claim, ids, allowed, corpus, nli, threshold):
    decisions = {}
    for label, verifier in (("baseline", baseline_verify), ("recovery", verify)):
        start = perf_counter()
        decision = verifier(claim, ids, allowed, corpus, nli, threshold)
        decisions[label] = decision | {"verification_ms": (perf_counter() - start) * 1000}
    return decisions


def summarize(rows):
    groups = {}
    variants = {"baseline": set(), "quantity_only": {"recovered_quantity"},
                "time_only": {"recovered_time"}, "sentence_only": {"sentence_nli"},
                "recovery": {"recovered_quantity", "recovered_time", "sentence_nli"}}
    for mode, methods in variants.items():
        verdicts = [row["recovery"] if row["recovery"]["method"] in methods else row["baseline"] for row in rows]
        labeled = [{"label": row["label"], "predictions": {mode: verdict["status"]}}
                   for row, verdict in zip(rows, verdicts)]
        result = metrics(labeled, mode)
        precision = result["per_label_precision"]["SUPPORTED"]
        recall = result["per_label_recall"]["SUPPORTED"]
        groups[mode] = result | {"support_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0}
        if mode in ("baseline", "recovery"):
            groups[mode]["latency_ms"] = latency([row[mode]["verification_ms"] for row in rows])
    return groups


def replay(nli, threshold):
    generation, audit, retrieval = (read(name) for name in ("generation", "claim-audit", "retrieval"))
    chunks = {hit["chunk_id"]: Evidence.model_validate(hit["evidence"])
              for row in retrieval["cases"] for hit in row["ranking"]}
    rows, questions = [], []
    for saved, labels in zip(generation["cases"], audit["cases"], strict=True):
        assert saved["id"] == labels["id"]
        question = {"id": saved["id"], "answerable": bool(saved["gold"]), "attempts": []}
        for draft, context in zip(saved["drafts"], saved["provider_evidence"], strict=True):
            allowed = {item["chunk_id"]: chunks[item["chunk_id"]] for item in context["evidence"]}
            attempt = []
            for claim in draft["draft"]["claims"]:
                text, ids = claim["text"], claim["evidence_ids"]
                row = {"id": saved["id"], "attempt": draft["attempt"], "claim": text, "evidence_ids": ids}
                row.update(run_trial(text, ids, allowed, chunks.values(), nli, threshold))
                if not draft["attempt"]:
                    label = next(item["label"] for item in labels["conditions"]["B_unverified"] if item["text"] == text)
                    row["label"] = "SUPPORTED" if label == "supported" else "INSUFFICIENT"
                    row["audit_label"] = label
                    rows.append(row)
                attempt.append(row)
            question["attempts"].append({"rows": attempt, "missing": draft["draft"]["missing"]})
        questions.append(question)
    coverage = {}
    for mode in ("baseline", "recovery"):
        initial, corrected, flagged = 0, 0, 0
        for question in questions:
            first = question["attempts"][0]
            statuses = [row[mode]["status"] for row in first["rows"]]
            accepted = "SUPPORTED" in statuses
            initial += accepted
            second = question["attempts"][1:]
            if second and "CONFLICTING" not in statuses and (first["missing"] or not statuses
                                                             or set(statuses) != {"SUPPORTED"}):
                statuses.extend(row[mode]["status"] for row in second[0]["rows"])
            corrected += "SUPPORTED" in statuses
            flagged += not accepted and any(row[mode]["status"] == "INSUFFICIENT" and
                                            row[mode]["method"] not in {"integrity", "atomicity"} for row in first["rows"])
        denominator = sum(question["answerable"] for question in questions)
        coverage[mode] = {"initial_answers": initial, "answers_after_saved_correction": corrected,
                          "answerable": denominator, "false_abstention": (denominator - corrected) / denominator,
                          "otherwise_unanswered_with_unresolved_review": flagged}
    return {"initial_metrics": summarize(rows), "coverage": coverage, "questions": questions}


def labeled_trials(cases, nli, threshold):
    rows = []
    for case in cases:
        sources = [evidence(text, index) for index, text in enumerate(case["evidence"])]
        allowed = {item.chunk_id: item for item in sources}
        ids = ["stale:1:1"] if case.get("citation") else [sources[0].chunk_id]
        row = case | run_trial(case["claim"], ids, allowed, sources, nli, threshold)
        rows.append(row)
    return {"metrics": summarize(rows), "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-only", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    os.environ["HF_HUB_OFFLINE"] = "1"
    threshold = float(os.getenv("VERIRAG_V2_NLI_THRESHOLD", "0.90"))
    nli = MultilingualNLI(os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL), os.getenv("VERIRAG_NLI_REVISION"))
    if args.holdout_only:
        fixture = Path("data/benchmarks/v25-recovery-holdout.json")
        cases = json.loads(fixture.read_bytes())["cases"]
        result = labeled_trials(cases, nli, threshold) | {
            "paid_requests": 0, "threshold": threshold, "nli_revision": nli.revision,
        }
        Path("results/v25-holdout.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
        print(json.dumps({mode: stats["accuracy"] for mode, stats in result["metrics"].items()}))
        return
    replay_result = replay(nli, threshold)
    fresh = json.loads(Path("data/benchmarks/v25-recovery.json").read_bytes())["cases"]
    hard = [{"id": item["id"], "label": item["label"], "claim": item["claim"], "evidence": [item["source"]]}
            for item in read("verification-ablation")["cases"] if item["group"] == "preserved_hard_negative"]
    output = {"paid_requests": 0, "threshold": threshold, "nli_revision": nli.revision, "replay": replay_result,
              "fresh": labeled_trials(fresh, nli, threshold), "preserved_hard_negatives": labeled_trials(hard, nli, threshold)}
    Path("results/v25-offline.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    print(json.dumps(replay_result["coverage"], indent=2))


if __name__ == "__main__":
    main()
