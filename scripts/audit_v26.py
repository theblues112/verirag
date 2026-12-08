"""Review paired live drafts against source text and aggregate manual labels."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.report_v26 import read
from src.evaluation.metrics import latency

ROOT = Path("results")
FIXTURE = Path("data/benchmarks/v26-test.json")


def cases():
    return {x["id"]: x for x in json.loads(FIXTURE.read_bytes())["questions"]}


def preview(row, spec):
    print(row["id"], spec["question"])
    print("GOLD", " | ".join(f"{i}={x['claim']}" for i, x in enumerate(spec["claims"], 1)))
    if row.get("error"):
        print("ERROR", row["error"])
    for attempt in row["drafts"]:
        operation = "correction" if attempt["attempt"] else "generation"
        allowed = {item["chunk_id"]: item["text"] for ctx in row["evidence"] if ctx["operation"] == operation
                   for item in ctx["evidence"]}
        print("  attempt", attempt["attempt"], "claims", len(attempt["draft"]["claims"]))
        for index, claim in enumerate(attempt["draft"]["claims"], 1):
            print(f"  {index}. {claim['text']}")
            for source in claim["evidence_ids"]:
                print(f"     [{source}] {allowed.get(source, '(unresolved)')}")


def average(values):
    return mean(values) if values else None


def aggregate(rows, specs, annotations):
    conditions = ("standard_rag", "verified_initial", "verified_with_correction")
    summaries = {name: [] for name in conditions}
    claim_pairs, failed, assisted = [], [], []
    for row in rows:
        spec = specs[row["id"]]
        group = row["id"].rsplit("-", 1)[0]
        required = ({"1a", "1b"} if group in {"test-30", "test-42"}
                    else {str(i) for i in range(1, len(spec["claims"]) + 1)})
        labels = annotations.get(row["id"])
        if not row["drafts"] or labels is None:
            failed.append({"id": row["id"], "reason": row.get("error") or "Manual audit pending"})
            continue
        claims = []
        for attempt, labels_for_attempt in zip(row["drafts"], labels, strict=True):
            for claim, label in zip(attempt["draft"]["claims"], labels_for_attempt, strict=True):
                codes, _, indexes = label.partition(":")
                if len(codes) == 1:
                    codes *= len(claim["evidence_ids"])
                if len(codes) != len(claim["evidence_ids"]) or any(code not in "SPNU" for code in codes):
                    raise ValueError(f"Invalid citation judgment for {row['id']}")
                facts = set(filter(None, indexes.split(",")))
                if not facts <= required:
                    raise ValueError(f"Unknown gold fact in {row['id']}")
                claims.append((attempt["attempt"], claim, dict(zip(claim["evidence_ids"], codes)), facts))

        def annotations_for(output, first_only=False):
            return next((item for item in claims if item[1]["text"] == output["text"]
                         and (not first_only or not item[0])
                         and set(output["evidence_ids"]) <= item[2].keys()), None)

        def judge(output, first_only=False):
            item = annotations_for(output, first_only)
            if item is None:
                raise ValueError(f"Missing audit claim for {row['id']}")
            codes = [item[2][cid] for cid in output["evidence_ids"]]
            supported = "S" in codes or (codes.count("P") > 1 and codes.count("P") == sum(
                code == "P" for code in item[2].values()))
            status = "supported" if supported else "uncertain" if "U" in codes else "unsupported"
            return status, item[3], codes

        initial = claims and row["drafts"][0]["draft"]["claims"] or []
        initial_trace = row["drafts"][0]["trace"]
        for claim, decision in zip(initial, initial_trace, strict=True):
            status, _, _ = judge(claim, True)
            if status != "uncertain":
                claim_pairs.append((status == "supported", decision["status"] == "SUPPORTED"))
        final = row.get("verified_with_correction")
        outputs = (initial, row["verified_initial"], final["verified_claims"] if final else None)
        for name, output in zip(conditions, outputs, strict=True):
            if output is None:
                continue
            judgments = [judge(item, name != "verified_with_correction") for item in output]
            all_facts, cited_facts, citations = set(), set(), []
            for status, facts, codes in judgments:
                all_facts.update(facts)
                if status == "supported":
                    cited_facts.update(facts)
                citations.extend(codes)
            target = len(required)
            statuses = Counter(status for status, _, _ in judgments)
            summaries[name].append({"id": row["id"], "answerable": bool(target),
                "strict": len(cited_facts) == target and all(code in "SP" for code in citations)
                          and statuses["uncertain"] == statuses["unsupported"] == 0
                          and (bool(target) or not output),
                "completeness": len(all_facts) / target if target else None,
                "citation_completeness": len(cited_facts) / target if target else None,
                "statuses": dict(statuses), "citations": dict(Counter(citations)), "abstained": not output,
                "conflicting": (final and final["status"] == "conflicting") if name == conditions[2]
                              else any(item["status"] == "CONFLICTING" for item in initial_trace)
                              if name == conditions[1] else None})
        for item in row.get("assisted_review", []):
            codes = [cite["chunk_id"] for cite in item["review_sources"]]
            reviewed = annotations_for({"text": item["text"], "evidence_ids": codes})
            assisted.append({"id": row["id"], "text": item["text"],
                             "manual_status": judge({"text": item["text"], "evidence_ids": codes})[0]
                             if reviewed else "unmatched"})
    metrics = {}
    for name, items in summaries.items():
        answerable = [item for item in items if item["answerable"]]
        unanswerable = [item for item in items if not item["answerable"]]
        citations, statuses = Counter(), Counter()
        for item in items:
            citations.update(item["citations"])
            statuses.update(item["statuses"])
        metrics[name] = {"cases": len(items), "answerable": len(answerable), "unanswerable": len(unanswerable),
            "strict_accuracy": average([item["strict"] for item in items]),
            "strict_answerable_accuracy": average([item["strict"] for item in answerable]),
            "completeness": average([item["completeness"] for item in answerable]),
            "citation_completeness": average([item["citation_completeness"] for item in answerable]),
            "citation_precision": (citations["S"] + citations["P"]) / sum(citations.values()) if citations else None,
            "unsupported_claim_rate": statuses["unsupported"] / sum(statuses.values()) if statuses else None,
            "uncertain_claims": statuses["uncertain"], "citations": dict(citations), "claims": dict(statuses),
            "false_abstention": average([item["abstained"] for item in answerable]),
            "unanswerable_detection": average([item["abstained"] for item in unanswerable]),
            "discrepancy_cases": [item for item in items if specs[item["id"]]["category"] == "conflict"]}
    tp = sum(gold and observed for gold, observed in claim_pairs)
    positives = sum(gold for gold, _ in claim_pairs)
    predictions = sum(observed for _, observed in claim_pairs)
    return {"metrics": metrics, "case_metrics": summaries, "not_audited": failed, "assisted_review": assisted,
            "verification": {"claims": len(claim_pairs), "true_supports": tp, "gold_supported": positives,
                             "predicted_supported": predictions, "precision": tp / predictions if predictions else None,
                             "recall": tp / positives if positives else None,
                             "f1": 2 * tp / (predictions + positives) if predictions + positives else None}}


def performance(live, ledger):
    final = [row["verified_with_correction"]["timing_ms"] for row in live["cases"]
             if "verified_with_correction" in row]
    groups = {}
    for operation in ("probe", "generation", "correction"):
        attempts = [row for row in ledger["ledger"] if row["operation"] == operation]
        durations = [row["elapsed_ms"] for row in attempts if "elapsed_ms" in row]
        groups[operation] = {"attempts": len(attempts), "http": dict(Counter(row.get("http") for row in attempts)),
                             "latency_ms": latency(durations) if durations else None}
    return {"processed": len(live["cases"]), "completed_pipeline": len(final), "request_groups": groups,
            "stages_ms": {key: latency([item[key] for item in final]) for key in final[0]} if final else {},
            "errors": [{"id": row["id"], "error": row["error"]} for row in live["cases"] if "error" in row]}


def plot(metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Standard RAG", "Verified initial", "Verified + correction"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for axis, keys, captions in (
        (axes[0], ("strict_answerable_accuracy", "citation_completeness"), ("Strict correctness", "Citation completeness")),
        (axes[1], ("citation_precision", "false_abstention"), ("Citation support precision", "False abstention")),
    ):
        for index, (key, caption) in enumerate(zip(keys, captions)):
            axis.bar([x + (index - .5) * .36 for x in range(3)], [row[key] for row in metrics.values()],
                     .34, label=caption, color=("#136c79", "#d2944a")[index])
        axis.set_xticks(range(3), labels, rotation=12)
        axis.set_ylim(0, 1.08)
        axis.legend(loc="upper center", bbox_to_anchor=(.5, 1.14))
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.18)
    fig.suptitle("VeriRAG V2.6 paired live answer audit", y=1.06)
    fig.savefig(ROOT / "v26-live-comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", nargs=2, type=int, metavar=("FIRST", "LAST"))
    parser.add_argument("--chart", action="store_true")
    args = parser.parse_args()
    live, specs = read("live"), cases()
    if args.preview:
        for row in live["cases"][args.preview[0] - 1:args.preview[1]]:
            preview(row, specs[row["id"]])
        return
    labels = json.loads((ROOT / "v26-live-labels.json").read_bytes())
    output = aggregate(live["cases"], specs, labels) | {
        "performance": performance(live, read("request-ledger")),
        "label_method": "One bilingual reviewer assessed gold fact coverage and each cited source without gate labels",
    }
    (ROOT / "v26-live-audit.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.chart:
        plot(output["metrics"])
    print(json.dumps({key: output[key] for key in ("metrics", "verification", "performance")}))


if __name__ == "__main__":
    main()
