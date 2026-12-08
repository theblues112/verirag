"""Offline verification ablation on labelled source claims and regression cases."""
import json
import os
import re
import runpy
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

import src.verification as verifier
import src.verification.facts as facts
from scripts.evaluate_v21 import source_fixture
from scripts.evaluate_v24 import save
from src.evaluation.metrics import LABELS, classification, mean
from src.pipeline import NLI_MODEL
from src.schemas import Evidence
from src.storage import RESULTS, digest
from src.verification.nli import MultilingualNLI


def evidence(text, index):
    cid = f"document-{index}:1:1"
    return Evidence(chunk_id=cid, document_id=f"document-{index}", document_version=1,
                    text=text, raw_text=text, content_type="paragraph",
                    source_locator={"kind": "lines", "start": 1, "end": 1})


def labels():
    frozen, sha = source_fixture("v2-heldout.json")
    texts = [case["text"] for case in frozen["cases"]]
    rows = []

    def add(claim, source, expected, group, extra=()):
        rows.append({"id": len(rows) + 1, "claim": claim, "source": source,
                     "extra": list(extra), "label": expected, "group": group})

    for i, claim in enumerate(texts):
        add(claim, claim, "SUPPORTED", "frozen_supported")
        add(claim, texts[(i + 1) % len(texts)], "INSUFFICIENT", "frozen_wrong_citation")
        add(claim, None, "INSUFFICIENT", "frozen_missing_citation")
    negative_raw = (RESULTS / "v23-replay.json").read_bytes()
    for item in json.loads(negative_raw)["hard_negatives"]:
        add(item["claim"], item["source"], item["expected"], "preserved_hard_negative")
    tests = Path("tests/test_numerical_constraints.py")
    positive = runpy.run_path(str(tests))["test_evidence_entails_constraint"]
    for claim, source in positive.pytestmark[0].args[1]:
        add(claim, source, "SUPPORTED", "constraint_regressions")
    add("Biên lợi nhuận hoạt động trong quý hai là 18 phần trăm.",
        "The operating margin increased to 18 percent in the second quarter.", "SUPPORTED", "bilingual_regressions")
    add("Operating margin quý hai là 18 phần trăm.",
        "The operating margin increased to 18 percent in the second quarter.", "SUPPORTED", "bilingual_regressions")
    add("Cost is USD 3 million in Q2 2024.", "Cost is USD 3 million in Q2 2024.", "CONFLICTING",
        "additional_conflict", ("Chi phí quý hai năm 2024 là 4 triệu USD.",))
    return rows, {"frozen_sha256": sha, "hard_negative_artifact_sha256": digest(negative_raw),
                  "constraint_test_file_sha256": digest(tests.read_bytes())}


class CachedNLI:
    def __init__(self, model):
        self.model, self.cache = model, {}

    def score(self, pairs):
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in self.cache))
        if missing:
            self.cache.update(zip(missing, self.model.score(missing)))
        return [self.cache[pair] for pair in pairs]


def metrics(rows, mode):
    pairs = [(row["label"], row["predictions"][mode]) for row in rows]
    baseline = classification(pairs)
    matrix = baseline["confusion"]
    precision, recall = {}, {}
    for label in LABELS:
        tp = matrix[label][label]
        predicted = sum(row[label] for row in matrix.values())
        expected = sum(matrix[label].values())
        precision[label] = tp / predicted if predicted else 0.0
        recall[label] = tp / expected if expected else 0.0
    return baseline | {"accuracy": mean([left == right for left, right in pairs]),
                       "macro_precision": mean(list(precision.values())), "macro_recall": mean(list(recall.values())),
                       "per_label_precision": precision, "per_label_recall": recall,
                       "false_supports": sum(a != "SUPPORTED" and b == "SUPPORTED" for a, b in pairs),
                       "false_rejections": sum(a == "SUPPORTED" and b != "SUPPORTED" for a, b in pairs)}


def main():
    load_dotenv()
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = MultilingualNLI(os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL), os.getenv("VERIRAG_NLI_REVISION"))
    nli = CachedNLI(model)
    threshold = float(os.getenv("VERIRAG_V2_NLI_THRESHOLD", ".90"))
    rows, fingerprints = labels()
    modes = ("integrity", "nli", "rules", "without_bilingual_mapping", "without_constraints", "combined")
    for row in rows:
        passages = [evidence(text, i) for i, text in enumerate(
            (row["source"], *row["extra"]) if row["source"] is not None else row["extra"])]
        registry = {item.chunk_id: item for item in passages}
        ids = [passages[0].chunk_id] if row["source"] is not None else []
        inputs = (row["claim"], ids, registry, passages)

        def check(strategy="combined"):
            return verifier.verify(*inputs, nli=nli, threshold=threshold, strategy=strategy)["status"]

        row["predictions"] = {name: check(name) for name in ("integrity", "nli", "rules", "combined")}
        with patch.object(facts, "SUBJECT_TERMS", re.compile(r"(?!)")), patch.object(
                facts, "matching_route", lambda a, b, _: a == b):
            row["predictions"]["without_bilingual_mapping"] = check()
        with patch.object(verifier, "parse_fact", lambda text: fact if (fact := facts.parse_fact(text))
                          and fact.constraint.kind == "exact" else None):
            row["predictions"]["without_constraints"] = check()
    held = [row for row in rows if row["group"].startswith("frozen")]
    save("verification-ablation", {"cases": rows, "label_counts": dict(Counter(row["label"] for row in rows)),
        "metrics": {mode: metrics(rows, mode) for mode in modes},
        "heldout_only": {mode: metrics(held, mode) for mode in modes},
        "threshold": threshold, "model_revision": model.revision, "fingerprints": fingerprints,
        "limitations": "The expanded set mixes held-out citation pairs with regression examples. The frozen subset has no contradiction or conflict labels. Zero-denominator class scores are set to zero."})
    print(f"Offline verification ablations completed on {len(rows)} labelled cases")


if __name__ == "__main__":
    main()
