import pytest


@pytest.fixture()
def indexed(tmp_path, monkeypatch):
    """Ingest the real data/ folder into a throw-away Chroma directory (no API key)."""
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from app.ingest import ingest

    return ingest()
