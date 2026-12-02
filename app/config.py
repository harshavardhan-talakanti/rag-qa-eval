"""Settings, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    chroma_dir: Path
    collection: str
    embed_model: str
    chunk_words: int
    chunk_overlap: int
    top_k: int
    min_score: float
    openai_api_key: str | None
    openai_base_url: str | None
    llm_model: str

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key)


def get_settings() -> Settings:
    """Build settings fresh each call so tests can override env vars."""
    return Settings(
        data_dir=Path(os.getenv("DATA_DIR", ROOT / "data")),
        chroma_dir=Path(os.getenv("CHROMA_DIR", ROOT / ".chroma")),
        collection=os.getenv("CHROMA_COLLECTION", "docs"),
        embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        chunk_words=int(os.getenv("CHUNK_WORDS", "120")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "20")),
        top_k=int(os.getenv("TOP_K", "4")),
        min_score=float(os.getenv("MIN_SCORE", "0.5")),
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    )
