"""Local embeddings via fastembed (ONNX, CPU, no API key)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from .config import get_settings


@lru_cache(maxsize=2)
def _model(name: str) -> TextEmbedding:
    return TextEmbedding(model_name=name)


def embed(texts: list[str], model_name: str | None = None) -> np.ndarray:
    """Return an (n, dim) array of L2-normalised vectors."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    name = model_name or get_settings().embed_model
    vectors = np.array(list(_model(name).embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def embed_query(text: str, model_name: str | None = None) -> np.ndarray:
    """Embed a search query (BGE models work best with a short instruction prefix)."""
    name = model_name or get_settings().embed_model
    prefix = "Represent this sentence for searching relevant passages: " if "bge" in name.lower() else ""
    return embed([prefix + text], name)[0]
