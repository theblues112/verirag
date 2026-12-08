"""Export a flat CSV and publication charts from completed V2.4 runs."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path("results")
CONDITIONS = ("A_mock", "B_unverified", "C_verified", "D_live")
RETRIEVERS = ("sparse", "dense", "hybrid", "hybrid_rerank", "sparse_translation")


def read(name):
    return json.loads((ROOT / f"v24-{name}.json").read_bytes())


def collect(retrieval, generation, ablation, ledger, audit=None):
    output = []

    def row(experiment, variant, group, values):
        for metric, value in values.items():
            if isinstance(value, dict) and set(value) <= {"median", "p95"}:
                row(experiment, variant, group, {f"{metric}_{key}": item for key, item in value.items()})
            elif isinstance(value, (int, float, str)) or value is None:
                output.append((experiment, variant, group, metric, value))

    for mode, groups in retrieval["metrics"].items():
        for group, values in groups.items():
            row("retrieval", mode, group, values)
    for mode, groups in generation["metrics"].items():
        for group, values in groups.items():
            row("generation", mode, group, values)
    cases = generation["cases"]
    first = {case["attempt_numbers"][0] for case in cases if case.get("drafts") and case.get("attempt_numbers")}
    live_calls = [request for request in ledger["ledger"]
                  if request["case"] != "probe" and not request["case"].startswith("translation-")]
    initial = [request for request in live_calls if request["attempt"] in first]
    for condition, requests in (("A_mock", []), ("B_unverified", initial), ("C_verified", initial),
                                ("D_live", live_calls)):
        row("generation", condition, "shared_request_allocation", {
            "requests": len(requests),
            "estimated_successful_usd": sum(float(request.get("estimated_usd", 0)) for request in requests),
        })
    drafts = [case for case in cases if case.get("drafts")]
    row("generation", "B_unverified", "gate_diagnostics", {
        "initial_claims": sum(len(case["drafts"][0]["draft"]["claims"]) for case in drafts),
        "initial_claims_rejected_by_gate": sum(case["initial_claims_rejected_by_gate"] for case in drafts),
    })
    if audit is not None:
        for condition, values in audit["summary"].items():
            claims = values["claims"]
            row("generation_audit", condition, "all", values | {
                "strict_correctness_and_completeness": values["strict_complete_and_correct"] / values["answerable"],
                "unsupported_claim_rate": values["unsupported"] / claims if claims else None,
                "strict_citation_support_precision": values["supported"] / claims if claims else None,
            })
    for group, key in (("mixed_label_suite", "metrics"), ("heldout_only", "heldout_only")):
        for mode, values in ablation[key].items():
            row("verification", mode, group, values)
    row("provider", "OpenAI", "all", {"requests": ledger["attempts"],
        "estimated_successful_usd": ledger["estimated_successful_usd"], **ledger["reported_tokens"]})
    calls = [item for item in ledger["ledger"] if "elapsed_ms" in item]
    for group, match in (("credential_probe", lambda case: case == "probe"),
                         ("generation_and_correction", lambda case: case != "probe" and not case.startswith("translation-")),
                         ("translation", lambda case: case.startswith("translation-"))):
        chosen = [item for item in calls if match(item["case"])]
        vals = sorted(item["elapsed_ms"] for item in chosen)
        if vals:
            cutoff = .95 * (len(vals) - 1)
            index = int(cutoff)
            p95 = vals[index] + (vals[min(index + 1, len(vals) - 1)] - vals[index]) * (cutoff - index)
            row("provider", "OpenAI", group, {"requests": len(chosen), "latency_median_ms": median(vals),
                "latency_p95_ms": p95, "estimated_successful_usd": sum(
                    float(item.get("estimated_usd", 0)) for item in chosen)})
    return output


def charts(retrieval, generation, ablation, audit=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.7), layout="constrained")
    fig.suptitle("VeriRAG V2.4 benchmark", fontsize=17, weight="bold")
    rank = retrieval["metrics"]
    modes = [name for name in RETRIEVERS if name in rank]
    display = dict(zip(RETRIEVERS, ("BM25", "Dense", "Hybrid", "Reranked", "Translated BM25")))
    ax = axes[0, 0]
    x = np.arange(len(modes))
    for i, k in enumerate((1, 5, 10)):
        ax.bar(x + (i - 1) * .24, [rank[m]["all"][f"recall_at_{k}"] for m in modes], .23,
               label=f"@{k}", color=("#317b77", "#78a9ad", "#c3d9d3")[i])
    ax.set_xticks(x, [display[m] for m in modes], rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_title("Retrieval recall")
    ax.legend(ncol=3)

    ax = axes[0, 1]
    metrics = ablation["metrics"]
    names = ("integrity", "nli", "rules", "without_bilingual_mapping", "without_constraints", "combined")
    labels = ("Integrity", "NLI", "Rules", "No bilingual map", "No constraints", "Combined")
    y = np.arange(len(names))
    ax.barh(y, [metrics[name]["macro_f1"] for name in names], color="#317b77")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_title("Verification macro-F1, expanded label suite")

    ax = axes[1, 0]
    answers = generation["metrics"]
    names = [name for name in CONDITIONS if name in answers]
    x = np.arange(len(names))
    has_audit = audit is not None and all(name in audit["summary"] for name in names)
    accuracy = [audit["summary"][name]["strict_complete_and_correct"] / audit["summary"][name]["answerable"]
                if has_audit else answers[name]["all"]["literal_match"] or 0 for name in names]
    ax.bar(x - .16, accuracy, .30,
           label="Audited correctness" if has_audit else "Literal gold match", color="#317b77")
    coverage = [audit["summary"][name]["claims"] / audit["summary"][name]["answerable"]
                if has_audit else answers[name]["all"]["coverage"] or 0 for name in names]
    ax.bar(x + .16, coverage, .30,
           label="Answer coverage", color="#d39d51")
    ax.set_xticks(x, [name[0] for name in names])
    ax.set_ylim(0, 1.08)
    ax.set_title("Answer quality" if has_audit else "Answer proxies")
    ax.legend()

    ax = axes[1, 1]
    measured = [name for name in ("A_mock", "D_live") if name in answers and answers[name]["all"]["latency_ms"]]
    if measured:
        x = np.arange(len(measured))
        for i, stat in enumerate(("median", "p95")):
            ax.bar(x + (i - .5)*.32, [answers[name]["all"]["latency_ms"][stat]/1000 for name in measured],
                   .30, label=stat.upper(), color=("#317b77", "#d39d51")[i])
        ax.set_xticks(x, [name[0] for name in measured])
        ax.legend()
    ax.set_ylabel("Seconds")
    ax.set_title("Measured answer latency")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
    fig.savefig(ROOT / "v24-comparison.png", dpi=170)
    plt.close(fig)


def main():
    retrieval, generation, ablation, ledger = (read(name) for name in (
        "retrieval", "generation", "verification-ablation", "request-ledger"))
    audit = read("claim-audit") if (ROOT / "v24-claim-audit.json").exists() else None
    rows = collect(retrieval, generation, ablation, ledger, audit)
    with (ROOT / "v24-summary.csv").open("w", newline="", encoding="utf-8") as output:
        csv.writer(output).writerows([("experiment", "condition", "group", "metric", "value"), *rows])
    charts(retrieval, generation, ablation, audit)
    print(f"Exported {len(rows)} summary rows and a four-panel chart")


if __name__ == "__main__":
    main()
