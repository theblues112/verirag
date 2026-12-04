import json
from pathlib import Path

import pytest

from scripts.ablate_v24 import evidence
from src.pipeline import Pipeline
from src.schemas import AskRequest, Draft
from src.verification import verify


CASES = json.loads(Path("data/benchmarks/v25-recovery.json").read_bytes())["cases"]
HARD_NEGATIVES = [
    case for case in json.loads(Path("results/v24-verification-ablation.json").read_bytes())["cases"]
    if case["group"] == "preserved_hard_negative"
]


class Overconfident:
    def score(self, pairs):
        return [{"entailment": 0.99, "contradiction": 0.0} for _ in pairs]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_recovery_respects_independent_labels(case):
    sources = [evidence(text, index) for index, text in enumerate(case["evidence"])]
    cited = sources[0].chunk_id if not case.get("citation") else "stale:1:1"
    result = verify(case["claim"], [cited], {item.chunk_id: item for item in sources}, sources)
    assert result["status"] == case["label"]


@pytest.mark.parametrize("case", HARD_NEGATIVES, ids=[str(case["id"]) for case in HARD_NEGATIVES])
def test_preserved_hard_negatives_with_overconfident_nli(case):
    source = evidence(case["source"], 0)
    result = verify(case["claim"], [source.chunk_id], {source.chunk_id: source}, [source], Overconfident())
    assert result["status"] == case["label"]


@pytest.mark.parametrize("id", ["conflict", "wrong-entity", "wrong-unit", "conditional"])
def test_nli_alone_cannot_decide_recoverable_measurement(id):
    case = next(case for case in CASES if case["id"] == id)
    sources = [evidence(text, index) for index, text in enumerate(case["evidence"])]
    result = verify(case["claim"], [sources[0].chunk_id], {item.chunk_id: item for item in sources},
                    sources, Overconfident())
    assert result["status"] == case["label"]


def test_sentence_recovery_uses_original_text_and_requires_mutual_entailment():
    source = evidence("A technician inspected the alarm. The file was archived.", 0)
    claim = "The alarm underwent inspection by a technician."

    class CheckedModel:
        def score(self, pairs):
            return [{"entailment": 0.97 if (premise, hypothesis) in {
                ("A technician inspected the alarm.", claim),
                (claim, "A technician inspected the alarm."),
            } else 0.01, "contradiction": 0.01} for premise, hypothesis in pairs]

    result = verify(claim, [source.chunk_id], {source.chunk_id: source}, [source], CheckedModel())
    assert result["status"] == "SUPPORTED"
    assert result["method"] == "sentence_nli"


def test_detected_contradiction_blocks_recovery():
    source = evidence("Temperature is 5 °C.", 0)

    class ModelMustNotRun:
        def score(self, pairs):
            raise AssertionError("Known quantity mismatch must bypass semantic inference")

    assert verify("Temperature is 6 °C.", [source.chunk_id], {source.chunk_id: source},
                  [source], ModelMustNotRun())["status"] == "CONTRADICTED"


def test_assisted_answer_keeps_unresolved_separate(tmp_path):
    class LocalProvider:
        name = "local-test"

        def session(self):
            return self

        def generate(self, question, language, evidence):
            cid = evidence[0]["chunk_id"]
            return Draft(language=language, missing=False, claims=[
                {"id": "1", "text": "Temperature is 5 °C.", "evidence_ids": [cid]},
                {"id": "2", "text": "Pressure is 5 °C.", "evidence_ids": [cid]},
                {"id": "3", "text": "Temperature is 6 °C.", "evidence_ids": [cid]},
                {"id": "4", "text": "Temperature is 5 °C.", "evidence_ids": ["stale:1:1"]},
            ])

    pipeline = Pipeline(tmp_path / "db", enabled=False, provider=LocalProvider())
    cid = pipeline.store.create("Test")["collection_id"]
    pipeline.store.put(cid, "record.txt", "text/plain", b"Temperature is 5 degrees. Temperature is 5 \xc2\xb0C.")
    request = AskRequest(collection_id=cid, question="Temperature?", mode="sparse")
    strict = pipeline.ask(request, correction=False)
    assisted = pipeline.ask(request.model_copy(update={"answering_mode": "assisted"}), correction=False)
    assert not strict["unresolved_claims"]
    assert assisted["answer"] == strict["answer"]
    assert assisted["verified_claims"] == strict["verified_claims"]
    assert [(claim["status"], claim["text"]) for claim in assisted["unresolved_claims"]] == [
        ("UNRESOLVED", "Pressure is 5 °C.")
    ]
