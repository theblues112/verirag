import json
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from src.generation import OpenAIProvider
from src.pipeline import Pipeline
from src.retrieval.ranking import Unavailable
from src.schemas import AskRequest


def wire(text="Revenue is 3 million in 2024.", ids=("x",)):
    return {"language": "en", "abstained": False, "abstention_reason": None, "is_partial": False,
            "claims": [{"claim_id": "c1", "text": text, "evidence_ids": list(ids)}]}


def fake(responses, **options):
    calls = []
    responses = iter(responses)

    def create(**kwargs):
        calls.append(kwargs)
        data = next(responses)
        if callable(data):
            data = data(kwargs)
        return SimpleNamespace(model="test-snapshot", choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=json.dumps(data)))],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=7), _request_id="req_test")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return OpenAIProvider("test", 2, client=client, **options), calls


def test_strict_schema_binding_and_single_repair():
    provider, calls = fake([wire(ids=("invented",)), wire()])
    session = provider.session()
    result = session.generate("How much?", "en", [{"chunk_id": "x"}])
    assert result.claims[0].evidence_ids == ["x"]
    assert result._model_version == "test-snapshot"
    assert [item.operation for item in session.calls] == ["generation", "repair"]
    assert sum(item.input_tokens for item in session.calls) == 24
    assert all(item["response_format"]["json_schema"]["strict"] for item in calls)


@pytest.mark.parametrize("invalid", [
    {"language": "en", "abstained": True, "abstention_reason": "out_of_scope",
     "is_partial": False, "claims": wire()["claims"]},
    wire(ids=()),
    wire() | {"confidence": 1},
    wire() | {"claims": wire()["claims"] * 2},
])
def test_invalid_draft_without_repair_budget(invalid):
    provider, calls = fake([invalid], call_cap=1)
    with pytest.raises(Unavailable, match="invalid structured"):
        provider.session().generate("How much?", "en", [{"chunk_id": "x"}])
    assert len(calls) == 1


def test_translation_preserves_protected_content_and_caches_only_success(monkeypatch):
    monkeypatch.setenv("VERIRAG_TRANSLATION_PROVIDER", "openai")
    provider, calls = fake([{"en": "Where was ZX-12 in New York in 2024?",
                             "vi": "ZX-12 ở đâu tại New York vào năm 2024?"},
                            {"en": "Where is ZX-22 in 2026?", "vi": "ZX-22 ở đâu năm 2026?"}])
    question = "ZX-12 ở đâu tại New York năm 2024?"
    assert len(provider.session().translate(question)) == 2
    assert len(provider.session().translate("  " + question)) == 2
    assert len(calls) == 1
    session = provider.session()
    for exception in (ValueError, Unavailable):
        with pytest.raises(exception):
            session.translate("ZX-12 ở đâu năm 2025?")
    assert len(calls) == 2


@pytest.mark.parametrize(("status", "message"), [(401, "credential"), (403, "permissions"), (429, "quota"), (500, "unavailable")])
def test_sanitized_failure_and_accounting(status, message):
    seen = []

    def handler(request):
        seen.append(request.url)
        return httpx.Response(status, json={"error": {"message": "private-provider-message"}}, headers={"x-request-id": "req_failure"})

    client = OpenAI(api_key="local-test-only", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    session = OpenAIProvider("test", 1, retries=2 if status in {401, 403} else 0, client=client).session()
    with pytest.raises(Unavailable, match=message) as error:
        session.generate("How much?", "en", [{"chunk_id": "x"}])
    assert "private-provider-message" not in str(error.value)
    assert len(seen) == 1
    assert session.calls[0].error_code == f"http_{status}"


def test_live_pipeline_filters_and_reverifies_correction(tmp_path):
    def respond(params, corrected):
        payload = json.loads(params["messages"][1]["content"])
        if corrected:
            assert payload["correction"]["rejected"][0]["status"] == "CONTRADICTED"
        return wire("Revenue is 3 million in 2024." if corrected else "Revenue is 9 million in 2024.",
                    (payload["evidence"][0]["chunk_id"],))

    provider, calls = fake([lambda p: respond(p, False), lambda p: respond(p, True)])
    pipeline = Pipeline(tmp_path / "db", enabled=False, provider=provider)
    with pytest.raises(Unavailable, match="verifier unavailable"):
        pipeline.ask(AskRequest(collection_id="missing", question="Revenue?", mode="sparse"))
    pipeline.nli = object()  # This case is decided by deterministic verification.
    collection = pipeline.store.create("Test")["collection_id"]
    pipeline.store.put(collection, "sales.txt", "text/plain", b"Revenue is 3 million in 2024.")
    result = pipeline.ask(AskRequest(collection_id=collection, question="Revenue in 2024?", retrieval_mode="sparse"))
    assert len(calls) == 2
    assert "9 million" not in result["answer"]
    assert "3 million" in result["answer"]
    assert result["usage"]["input_tokens"] == 24
    assert [item["operation"] for item in result["usage"]["calls"]] == ["generation", "correction"]
    assert [item["status"] for item in result["claims"]] == ["CONTRADICTED", "SUPPORTED"]
    assert len(result["verified_claims"]) == 1


def test_live_config_missing_key_does_not_use_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIRAG_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pipeline = Pipeline(tmp_path / "db", enabled=False)
    assert pipeline.provider is None
    assert pipeline.provider_mode == "openai"
    assert "OPENAI_API_KEY" in pipeline.provider_error


def test_retry_after_and_hard_run_call_cap(monkeypatch):
    delays = []
    monkeypatch.setattr("src.generation.sleep", delays.append)
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(429, headers={"retry-after-ms": "250"}, json={"error": {"message": "rate"}})

    client = OpenAI(api_key="local-test-only", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = OpenAIProvider("test", 1, retries=1, max_run_calls=2, client=client)
    session = provider.session()
    with pytest.raises(Unavailable, match="quota"):
        session.generate("Revenue?", "en", [{"chunk_id": "x"}])
    assert delays == [0.25]
    assert len(attempts) == 2 and len(provider.run_usage) == 2
    assert session.remaining == 3
    with pytest.raises(Unavailable, match="benchmark call budget"):
        provider.session().generate("Revenue?", "en", [{"chunk_id": "x"}])
    assert len(attempts) == 2


def test_deleted_evidence_cannot_be_returned_after_generation(tmp_path):
    def respond(params):
        chunk = json.loads(params["messages"][1]["content"])["evidence"][0]["chunk_id"]
        pipeline.store.delete(collection, document["document_id"])
        return wire(ids=[chunk])

    provider, _ = fake([respond])
    pipeline = Pipeline(tmp_path / "db", enabled=False, provider=provider)
    pipeline.nli = object()
    collection = pipeline.store.create("Test")["collection_id"]
    document = pipeline.store.put(collection, "sales.txt", "text/plain", b"Revenue is 3 million in 2024.")
    with pytest.raises(Unavailable, match="collection changed"):
        pipeline.ask(AskRequest(collection_id=collection, question="Revenue in 2024?", mode="sparse"))
