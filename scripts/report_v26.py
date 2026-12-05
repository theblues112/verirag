"""Produce reproducible summary tables, group bootstrap intervals, and charts."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path("results")
MODES = ("sparse", "dense", "hybrid", "hybrid_rerank")
LABELS = ("BM25", "Dense", "Hybrid RRF", "Hybrid + reranker")


def read(name):
    return json.loads((ROOT / f"v26-{name}.json").read_bytes())


def intervals(cases):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in cases:
        if row.get("gold"):
            # The three phrasings share one information need.
            group = row["id"].rsplit("-", 1)[0]
            grouped[row["mode"]][group].append(len(set(row["ranking"][:5]) & set(row["gold"])) / len(row["gold"]))
    keys = sorted(set.intersection(*(set(values) for values in grouped.values())))
    rng = random.Random(26)
    samples = {mode: [] for mode in grouped}
    paired = {mode: [] for mode in grouped if mode != "dense" and "dense" in grouped}
    for _ in range(2000):
        drawn = rng.choices(keys, k=len(keys))
        scores = {mode: mean(mean(groups[group]) for group in drawn) for mode, groups in grouped.items()}
        for mode, value in scores.items():
            samples[mode].append(value)
            if mode in paired:
                paired[mode].append(value - scores["dense"])

    def percentiles(values):
        ordered = sorted(values)
        return [ordered[49], ordered[1949]]

    return {"information_needs": len(keys), "resamples": 2000,
            "recall_at_5_95pct": {mode: percentiles(values) for mode, values in samples.items()},
            "paired_difference_vs_dense_95pct": {mode: percentiles(values) for mode, values in paired.items()}}


def chart(retrieval, ablation, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("VeriRAG V2.6 authentic document evaluation")
    rank = [retrieval[mode]["all"] for mode in MODES if mode in retrieval]
    names = [label for mode, label in zip(MODES, LABELS) if mode in retrieval]
    positions = range(len(rank))
    for index, key in enumerate(("recall_at_1", "recall_at_5", "recall_at_10")):
        axes[0, 0].bar([n + (index - 1) * .24 for n in positions], [row[key] for row in rank], .23,
                        label=f"@{(1, 5, 10)[index]}", color=("#136c79", "#5da5ac", "#adcfd0")[index])
    axes[0, 0].legend()
    axes[0, 0].set_title("Gold passage recall")
    axes[0, 1].bar(names, [row["complete_evidence_at_5"] for row in rank], color="#136c79")
    axes[0, 1].set_title("All passages retrieved at 5")
    for ax in axes[0]:
        ax.set_xticks(positions, names, rotation=12)
        ax.set_ylim(0, 1.05)
    for index, key in enumerate(("median", "p95")):
        axes[1, 0].bar([n + (index - .5) * .35 for n in positions],
                       [row["latency_ms"][key] / 1000 for row in rank], .34, label=key.upper(),
                       color=("#136c79", "#d2944a")[index])
    axes[1, 0].set_xticks(positions, names, rotation=12)
    axes[1, 0].set_ylabel("Seconds")
    axes[1, 0].set_title("Independent retrieval latency")
    axes[1, 0].legend()
    labels = {"full": "Full verifier", "no_nli": "No NLI", "no_multilingual_normalization": "No lexical normalization",
              "no_constraints": "No interval rules", "no_quantity_recovery": "No quantity recovery",
              "no_temporal_recovery": "No temporal recovery", "no_sentence_recovery": "No sentence recovery"}
    axes[1, 1].barh([labels[key] for key in ablation], [row["macro_f1"] for row in ablation.values()], color="#136c79")
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlim(0, 1.05)
    axes[1, 1].set_title("Verification ablations, four-label macro F1")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse-only", action="store_true")
    args = parser.parse_args()
    prefix = "v26-sparse" if args.sparse_only else "v26"
    retrieval, ablation = read("retrieval-sparse" if args.sparse_only else "retrieval"), read("ablation")
    if not args.sparse_only and set(retrieval["complete_modes"]) != set(MODES):
        raise ValueError("Four retrieval modes must finish before reporting")
    bounds = intervals(retrieval["cases"])
    (ROOT / f"{prefix}-recall-intervals.json").write_text(json.dumps(bounds, indent=2) + "\n", encoding="utf-8")
    fixture = json.loads(Path("data/benchmarks/v26-test.json").read_bytes())
    questions = {question["id"]: question for question in fixture["questions"]}
    missed = []
    for row in retrieval["cases"]:
        if "error" in row:
            missed.append(row | {"question": questions[row["id"]]["question"], "failure": "execution_error"})
        elif missing := sorted(set(row["gold"]) - set(row["ranking"][:5])):
            missed.append(row | {"question": questions[row["id"]]["question"], "missing_at_5": missing,
                                 "failure": "incomplete_evidence_at_5"})
    decisions = [{"id": row["id"], "claim": row["claim"], "sources": row["sources"], "expected": row["label"],
                  "decision": row["decisions"]["full"]} for row in ablation["cases"]
                 if row["predictions"]["full"] != row["label"]]
    (ROOT / f"{prefix}-failures.json").write_text(json.dumps({"retrieval": missed, "verification": decisions},
                                                     indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (ROOT / f"{prefix}-metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mode", "group", "metric", "value"))
        for mode, groups in retrieval["metrics"].items():
            for group, summary in groups.items():
                for key, value in summary.items():
                    if key == "latency_ms":
                        writer.writerows((mode, group, f"latency_ms_{item}", number) for item, number in value.items())
                    else:
                        writer.writerow((mode, group, key, value))
    chart(retrieval["metrics"], ablation["metrics"], ROOT / f"{prefix}-comparison.png")
    print("Exported grouped metrics, paired intervals and comparison chart")


if __name__ == "__main__":
    main()
