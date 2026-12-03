import json
import os

from dotenv import load_dotenv

from src.pipeline import NLI_MODEL
from src.storage import RESULTS, ROOT, digest
from src.verification.nli import MultilingualNLI


def main():
    load_dotenv()
    fixture = (ROOT / "data/benchmarks/v2-nli-development.json").read_bytes()
    cases = json.loads(fixture)
    nli = MultilingualNLI(os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL), os.getenv("VERIRAG_NLI_REVISION"))
    scores = nli.score([(item["premise"], item["claim"]) for item in cases])
    accuracy = {}
    for threshold in (0.70, 0.75, 0.80, 0.85, 0.90):
        predictions = ["SUPPORTED" if item["entailment"] >= threshold else
                       "CONTRADICTED" if item["contradiction"] >= threshold else "INSUFFICIENT" for item in scores]
        accuracy[str(threshold)] = sum(item["label"] == prediction for item, prediction in zip(cases, predictions))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "v2-nli-development.json").write_text(json.dumps({
        "fixture_sha256": digest(fixture), "model_revision": nli.revision,
        "correct_by_threshold": accuracy, "cases": [item | {"scores": score} for item, score in zip(cases, scores)]
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Correct decisions out of {len(cases)}: {accuracy}")


if __name__ == "__main__":
    main()
