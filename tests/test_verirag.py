from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from examples.curriculum.api import app
from examples.curriculum.query import analyze
from src.retrieval.fusion import fuse
from examples.curriculum.storage import PROCESSED, RAW


@pytest.fixture
def client(monkeypatch):
    if not (PROCESSED / "manifest.json").is_file() or not RAW.is_file():
        pytest.skip("Ingest the authorized local curriculum to run source-backed regression tests")
    monkeypatch.setenv("VERIRAG_LOAD_MODELS", "0")
    monkeypatch.setenv("VERIRAG_PROVIDER", "mock")
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(("claim", "ids", "status"), [
    ("COMP3020 has 4 credits.", ["p008_comp3020"], "SUPPORTED"),
    ("COMP3020 has 3 total credits.", ["p008_comp3020"], "CONTRADICTED"),
    ("COMP4870 requires 640 credits.", ["p010_comp4870"], "CONTRADICTED"),
    ("Main Track Year 1 Fall: 14 credits.", ["p012_main_track_year_1_fall"], "CONTRADICTED"),
    ("Machine Learning uses PyTorch assignments.", ["p033_description_comp3020"], "INSUFFICIENT"),
    ("HASS1010 is unambiguously Philosophy.", ["p008_hass1010"], "CONFLICTING"),
    ("COMP3020 has 4 credits.", ["p008_comp2030"], "INSUFFICIENT"),
    ("COMP3020 has 4 credits.", ["nonexistent"], "INSUFFICIENT"),
    ("Main Track Year 1 Fall: 16 credits.", ["p013_pathway_track_year_1_fall"], "INSUFFICIENT"),
    ("COMP3020 có 4 tín chỉ.", ["p008_comp3020"], "SUPPORTED"),
    ("COMP3020 has 4 credits for cohort 2025–2029.", ["p008_comp3020"], "INSUFFICIENT"),
    ("Databases and Database Systems has 3 credits.", ["p009_comp3030"], "CONFLICTING"),
])
def test_verify_regressions(client, claim, ids, status):
    response = client.post("/verify", json={"claim": claim, "evidence_ids": ids})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == status
    if claim.startswith("HASS1010"):
        assert {item["page"] for item in result["conflicts"]} == {8, 22}


def test_api_modes_and_source(client):
    assert client.get("/health").json()["readiness"]["sparse"]
    metadata = client.get("/documents").json()
    doc = metadata[0]["document_id"]
    assert client.get(f"/documents/{doc}/pages/8").content.startswith(b"\x89PNG")
    assert client.get(f"/documents/{doc}/pages/38").status_code == 404
    assert client.get("/documents/unknown/pages/8").status_code == 404
    assert client.get(f"/documents/{doc}/pages/0").status_code == 422
    payload = {"question": "COMP3020 có bao nhiêu credits?", "mode": "sparse"}
    response = client.post("/search", json=payload).json()
    assert response["language"] == "mixed"
    assert "p008_comp3020" in [hit["chunk_id"] for hit in response["results"]]
    assert client.post("/search", json={**payload, "top_k": 21}).status_code == 422
    assert client.post("/search", json={**payload, "mode": "dense"}).status_code == 503
    assert set(client.post("/compare", json=payload).json()) == {"sparse", "dense", "hybrid", "hybrid_rerank"}
    assert client.get("/evaluation/results").status_code == 200
    assert client.get("/").status_code == 200


def test_verified_answer_and_abstention(client):
    result = client.post("/ask", json={"question": "Môn học máy có bao nhiêu tín chỉ?", "mode": "sparse"}).json()
    assert result["status"] == "supported"
    assert "4 tín chỉ" in result["answer"]
    assert result["citations"]
    result = client.post("/ask", json={"question": "ABCD9999 has how many credits?", "mode": "sparse"}).json()
    assert result["status"] == "abstained"
    assert not result["citations"]
    result = client.post("/ask", json={
        "question": "How many credits is COMP3020 for cohort 2025–2029?", "mode": "sparse"}).json()
    assert result["status"] == "abstained"
    result = client.post("/ask", json={"question": "HASS1010 là môn gì?", "mode": "sparse"}).json()
    assert result["status"] == "conflicting"
    assert {fact["source_page"] for claim in result["claims"]
            for fact in claim["conflict_observations"]} == {8, 22}


def test_generation_verifies_text_and_context(client, monkeypatch):
    from examples.curriculum.schemas import Claim, Draft, Fact

    service = app.state.pipeline
    good = Fact(entity="COMP3020", attribute="total_credits", value=4, unit="credits")
    draft = Draft(language="en", claims=[
        Claim(id="wrong", text="COMP3020 has 9 credits.", evidence_ids=["p008_comp3020"], fact=good),
        Claim(id="outside", text="COMP3020 has 4 credits.", evidence_ids=["p008_unavailable"]),
    ])
    monkeypatch.setattr(service.provider, "generate", lambda *args: draft)
    response = client.post("/ask", json={"question": "COMP3020 credits?", "mode": "sparse"}).json()
    assert response["status"] == "abstained"
    assert "9 credits" not in response["answer"]
    assert "4 credits" not in response["answer"]
    assert {claim["status"] for claim in response["claims"]} == {"contradicted", "insufficient"}


def test_timeouts(client, monkeypatch):
    from time import sleep

    monkeypatch.setattr(app.state, "timeout", 0.001)
    service = app.state.pipeline
    monkeypatch.setattr(service.retriever, "search", lambda *args: sleep(0.05))
    response = client.post("/search", json={"question": "test", "mode": "sparse"})
    assert response.status_code == 504


def test_query_and_rrf():
    query = analyze("học máy có bao nhiêu credits?")
    assert query.language == "mixed"
    assert query.entities == ("COMP3020",)
    assert "học máy" in query.text
    assert analyze("law1010 prerequisites").entities == ("LAW1010",)
    assert fuse(([("b", 1), ("a", 1)], [("a", 1), ("b", 1)])) == [
        ("a", 1 / 61 + 1 / 62), ("b", 1 / 61 + 1 / 62)]


def test_provider_retries_invalid_json():
    from examples.curriculum.generation import OpenAIProvider
    from examples.curriculum.retrieval import Unavailable

    def reply(content):
        return SimpleNamespace(model="configured-snapshot", choices=[
            SimpleNamespace(message=SimpleNamespace(content=content))])

    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.model = "configured"
    provider.client = Mock()
    create = provider.client.chat.completions.create
    create.side_effect = [reply("malformed"), reply('{"language":"en","claims":[],"missing":true}')]
    draft = provider.generate("Question", "en", [])
    assert draft.missing and draft._model_version == "configured-snapshot"
    assert create.call_count == 2
    create.reset_mock(side_effect=True)
    create.side_effect = [reply("malformed"), reply("still malformed")]
    with pytest.raises(Unavailable):
        provider.generate("Question", "en", [])
    assert create.call_count == 2
