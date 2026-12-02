"""Chroma vector store (local, persistent)."""
from __future__ import annotations

from dataclasses import dataclass

import chromadb

from .chunking import Chunk
from .config import Settings, get_settings
from .embeddings import embed, embed_query


@dataclass(frozen=True)
class Hit:
    doc_id: str
    chunk_id: str
    text: str
    score: float  # cosine similarity, higher is better (1.0 = identical direction)


def get_collection(settings: Settings | None = None):
    s = settings or get_settings()
    client = chromadb.PersistentClient(path=str(s.chroma_dir))
    # hnsw:space=cosine makes Chroma rank by cosine distance
    return client.get_or_create_collection(s.collection, metadata={"hnsw:space": "cosine"})


def reset_collection(settings: Settings | None = None):
    s = settings or get_settings()
    client = chromadb.PersistentClient(path=str(s.chroma_dir))
    try:
        client.delete_collection(s.collection)
    except Exception:  # collection did not exist yet
        pass
    return get_collection(s)


def add_chunks(chunks: list[Chunk], settings: Settings | None = None) -> int:
    s = settings or get_settings()
    col = get_collection(s)
    if not chunks:
        return 0
    vectors = embed([c.embed_text for c in chunks], s.embed_model)
    col.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors.tolist(),
        documents=[c.text for c in chunks],
        metadatas=[{"doc_id": c.doc_id, "index": c.index} for c in chunks],
    )
    return len(chunks)


def search(query: str, k: int | None = None, settings: Settings | None = None) -> list[Hit]:
    s = settings or get_settings()
    col = get_collection(s)
    if col.count() == 0:
        return []
    res = col.query(
        query_embeddings=[embed_query(query, s.embed_model).tolist()],
        n_results=min(k or s.top_k, col.count()),
    )
    hits = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append(Hit(doc_id=meta["doc_id"], chunk_id=cid, text=doc, score=1.0 - float(dist)))
    return hits
