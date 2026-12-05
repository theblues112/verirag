from types import SimpleNamespace

import pytest

from scripts.ablate_v24 import evidence
from src.generation import OpenAIProvider
from src.pipeline import plan_correction
from src.retrieval.ranking import Unavailable
from src.schemas import Draft
from src.verification import decision, verify


class OptimisticNLI:
    def score(self, pairs):
        return [{"entailment": .99, "contradiction": 0.0} for _ in pairs]


def check(claim, sources, *, question="", nli=None):
    items = [evidence(text, index) for index, text in enumerate(sources)]
    allowed = {item.chunk_id: item for item in items}
    return verify(claim, list(allowed), allowed, items, nli=nli, question=question)


@pytest.mark.parametrize(("question", "claim", "source"), [
    ("How many credits does EHU require?", "EHU requires 128 credits.", "Western Valley University requires 128 credits."),
    ("How many credits does EHU require?", "It requires 128 credits.", "Western Valley University requires 128 credits."),
    ("What was Alder Corporation's profit?", "Birch Corporation reported profit of 8.", "Birch Corporation reported profit of 8."),
    ("What is the XR500 capacity?", "XR500 capacity reaches 8 units.", "The XR400 capacity reaches 8 units."),
    ("What did Alder Corporation report in 2024?", "Alder Corporation reported revenue of 8 in 2023.",
     "Alder Corporation reported revenue of 8 in 2023."),
    ("What was the 2024 revenue?", "Alder Corporation reported revenue of 8 in 2024.",
     "Alder Corporation reported revenue of 8 in 2023 and revenue of 6 in 2024."),
])
def test_scope_does_not_borrow_overconfident_nli(question, claim, source):
    assert check(claim, [source], question=question, nli=OptimisticNLI())["status"] == "INSUFFICIENT"


def test_explicit_initialism_and_bilingual_name_are_grounded():
    result = check("EHU requires 122 credits.", ["Eastern Harbor University requires 122 credits."],
                   question="How many credits does Eastern Harbor University require?", nli=OptimisticNLI())
    assert result["status"] == "SUPPORTED"
    result = check("Hong Duc University requires 128 credits.", ["Đại học Hồng Đức yêu cầu 128 tín chỉ."],
                   nli=OptimisticNLI())
    assert result["status"] == "SUPPORTED"


def test_reverification_rejects_changed_citation_set(monkeypatch):
    def verifier(claim, ids, *args):
        return (decision("SUPPORTED", "nli", "full citations", ids[:1]) if len(ids) > 1 else
                decision("INSUFFICIENT", "nli", "retained set does not entail"))

    monkeypatch.setattr("src.verification.verify_v25", verifier)
    result = check("The procedure is optional.", ["The procedure applies.", "The procedure is optional."])
    assert (result["status"], result["method"], result["evidence_ids"]) == (
        "INSUFFICIENT", "citation_consistency", [])


def test_joint_support_retains_both_passages():
    claim = "Temperature is 5 °C and mass is 2 kg."
    assert check(claim, ["Temperature is 5 °C.", "Mass is 2 kg."])["evidence_ids"] == [
        "document-0:1:1", "document-1:1:1"]
    assert check(claim, ["Temperature is 5 °C.", "Distance is 2 km."])["status"] == "INSUFFICIENT"


def test_existing_conflict_and_exception_stay_guarded():
    assert check("Temperature is 5 °C.", ["Temperature is 5 °C.", "Temperature is 6 °C."])["status"] == "CONFLICTING"
    assert check("Mass is 2 kg.", ["Mass is 2 kg. This applies only to premium orders."])["status"] == "INSUFFICIENT"


def test_joint_support_does_not_split_shared_applicability():
    result = check("Temperature is 5 °C and mass is 2 kg when operating.",
                   ["Temperature is 5 °C.", "Mass is 2 kg when operating."])
    assert result["status"] == "INSUFFICIENT"


@pytest.mark.parametrize(("content", "finish", "expected"), [
    ("{invalid", "stop", "schema_json_invalid"),
    ("{}", "length", "finish_length"),
    ('{"language":"en","abstained":false,"abstention_reason":null,"is_partial":false,'
     '"claims":[{"claim_id":"c","text":"Available.","evidence_ids":["unknown"]}]}', "stop", "unbound_citation"),
])
def test_http_success_records_sanitized_output_failure(content, finish, expected):
    response = SimpleNamespace(model="test", choices=[SimpleNamespace(
        finish_reason=finish, message=SimpleNamespace(content=content))], usage=None, _request_id="test-request")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response)))
    session = OpenAIProvider("test", 1, client=client, call_cap=1).session()
    with pytest.raises(Unavailable, match=expected):
        session.generate("Is it available?", "en", [{"chunk_id": "known"}])
    assert session.calls[0].error_code == expected
    assert session.calls[0].request_id == "test-request"


def test_correction_routing_is_bounded_by_failure_type():
    draft = Draft(language="en", claims=[])
    assert plan_correction(draft, []) == "evidence_expansion"
    assert plan_correction(draft, [decision("CONTRADICTED", "structured", "Wrong measurement")]) == "scoped_regeneration"
    assert plan_correction(draft.model_copy(update={"abstention_reason": "out_of_scope"}), []) == "abstain"
