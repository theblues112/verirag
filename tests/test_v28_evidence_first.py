from types import SimpleNamespace

import pytest

from src.generation.evidence_first import BoundAnswer, Extraction, exact_difference
from src.pipeline import Pipeline
from src.retrieval.ranking import Unavailable
from src.schemas import AskRequest


class ScriptedProvider:
    name = "offline-scripted"
    model = "fixture"

    def __init__(self, change_record=None, change_answer=None):
        self.change_record = change_record or {}
        self.change_answer = change_answer or {}
        self.operations = []

    def call(self, schema, operation, messages):
        import json

        self.operations.append(operation)
        payload = json.loads(messages[-1]["content"])
        if schema is Extraction:
            chunk = payload["evidence"][0]
            return Extraction(records=[{
                "id": "r1", "source_id": chunk["chunk_id"], "quote": "Temperature is at most 8 °C.",
                "subject": "Temperature", "relation": "is", "operator": "at most", "value": "8", "unit": "°C",
                "object": None, "temporal": None, "condition": None, "qualifier": None, "negative": False,
                "modality": None,
            } | self.change_record])
        assert schema is BoundAnswer
        return BoundAnswer(claims=[{"text": "Temperature is at most 8 °C.", "record_ids": ["r1"]} |
                                   self.change_answer], partial=False)


def run(tmp_path, provider, source=b"Temperature is at most 8 \xc2\xb0C."):
    pipe = Pipeline(tmp_path / "db", enabled=False, provider=provider)
    cid = pipe.store.create("Offline demonstration")["collection_id"]
    pipe.store.put(cid, "temperature.txt", "text/plain", source)
    return pipe.ask(AskRequest(collection_id=cid, question="What is the maximum temperature?",
                               mode="sparse", architecture="evidence_first"))


def test_end_to_end_bounded_claim_with_original_span(tmp_path):
    provider = ScriptedProvider()
    output = run(tmp_path, provider)
    assert output["status"] == "supported"
    assert provider.operations == ["evidence_extraction", "evidence_synthesis"]
    claim = output["verified_claims"][0]
    record = output["evidence_experiment"]["validated"][0]
    assert claim["record_ids"] == ["r1"] and claim["evidence_ids"] == [record["source_id"]]
    assert record["start"] == 0 and record["end"] == len(record["quote"])
    assert record["document_version"] == 1


@pytest.mark.parametrize(("changes", "why"), [
    ({"quote": "Temperature is at most 9 °C."}, "unknown_source_or_unbound_span"),
    ({"source_id": "stale:2:1"}, "unknown_source_or_unbound_span"),
    ({"subject": "Pressure"}, "quantitative_scope_changed"),
    ({"operator": None}, "quantitative_scope_changed"),
    ({"negative": True}, "polarity_or_modality_unbound"),
])
def test_extraction_rejects_invalid_records_without_synthesis(tmp_path, changes, why):
    provider = ScriptedProvider(change_record=changes)
    output = run(tmp_path, provider)
    assert not output["verified_claims"]
    assert provider.operations == ["evidence_extraction"]
    assert output["evidence_experiment"]["rejected"][0]["reason"] == why


@pytest.mark.parametrize("changes", [{"record_ids": ["fabricated"]}, {"text": "Temperature is exactly 8 °C."}])
def test_synthesis_cannot_escape_validated_records(tmp_path, changes):
    output = run(tmp_path, ScriptedProvider(change_answer=changes))
    assert output["status"] == "abstained"
    assert output["evidence_experiment"]["answer_rejections"]


def test_evidence_first_does_not_fall_back(tmp_path):
    with pytest.raises(Unavailable, match="structured provider"):
        run(tmp_path, SimpleNamespace(name="mock"))


def test_deterministic_arithmetic_requires_exact_comparable_requested_records():
    records = {"x": {"assertion": "Revenue is 5 USD in 2023.", "source_id": "x:1:1"},
               "y": {"assertion": "Revenue is 8 USD in 2024.", "source_id": "y:1:1"}}
    question = "What is the absolute difference in revenue between 2023 and 2024?"
    assert exact_difference(question, "en", records) == (
        "The absolute difference in revenue between 2023 and 2024 is 3 USD.", ["x:1:1", "y:1:1"])
    assert exact_difference(question.replace("revenue", "salary"), "en", records) is None
    records["y"]["assertion"] = "Revenue is at most 8 USD in 2024."
    assert exact_difference(question, "en", records) is None


def test_vietnamese_qualitative_record_does_not_need_a_numeric_value(tmp_path):
    provider = ScriptedProvider(
        change_record={"quote": "Thời gian nghỉ là tùy chọn.", "subject": "Thời gian nghỉ", "relation": "là",
                       "object": "tùy chọn", "operator": None, "value": None, "unit": None},
        change_answer={"text": "Thời gian nghỉ là tùy chọn."},
    )
    assert run(tmp_path, provider, "Thời gian nghỉ là tùy chọn.".encode())["status"] == "supported"
