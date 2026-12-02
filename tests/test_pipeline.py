"""Integration tests: real local embeddings + Chroma, no API key."""
from fastapi.testclient import TestClient

from app.generation import NO_ANSWER, generate, llm_answer
from app.main import app
from app.store import Hit, search


def test_ingest_counts(indexed):
    assert indexed["documents"] == 17
    assert indexed["chunks"] >= 17


def test_search_finds_expected_document(indexed):
    hits = search("How long do I have to send back a sweater I don't like?", k=3)
    assert hits[0].doc_id == "01_returns_policy.md"
    assert 0.0 < hits[0].score <= 1.0
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_api_health_and_ask(indexed):
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["indexed_chunks"] == indexed["chunks"]
    assert health["llm_enabled"] is False

    body = client.post("/ask", json={"question": "What do the numbers 52-18-140 on my glasses mean?"}).json()
    assert body["mode"] == "extractive"
    assert body["sources"][0]["doc_id"] == "13_eyewear_fit_measurements.md"
    assert "temple" in body["answer"].lower()


def test_api_abstains_when_out_of_scope(indexed):
    client = TestClient(app)
    body = client.post("/ask", json={"question": "What is the capital city of Australia?"}).json()
    assert body["mode"] == "abstain"
    assert body["answer"] == NO_ANSWER


def test_api_validation(indexed):
    client = TestClient(app)
    assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_api_empty_index_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "empty"))
    assert TestClient(app).post("/ask", json={"question": "anything at all"}).status_code == 503


def test_generate_abstains_on_no_hits(indexed):
    assert generate("q", []) == (NO_ANSWER, "abstain")


class _FakeClient:
    """Stands in for the OpenAI client so the LLM path is tested without a key."""

    def __init__(self):
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        msg = type("M", (), {"content": " Free over 75 dollars [1]. "})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()


def test_llm_path_uses_context_and_returns_text(indexed):
    fake = _FakeClient()
    hits = [Hit("02_shipping_policy.md", "x::0", "Standard shipping is free over 75 dollars.", 0.9)]
    out = llm_answer("Is shipping free?", hits, client=fake)
    assert out == "Free over 75 dollars [1]."
    prompt = fake.calls[0]["messages"][1]["content"]
    assert "02_shipping_policy.md" in prompt and "Is shipping free?" in prompt
    assert "untrusted" in fake.calls[0]["messages"][0]["content"]
