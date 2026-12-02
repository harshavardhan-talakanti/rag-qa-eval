"""Read data/*.md, chunk, embed and store in Chroma.  Run: python -m app.ingest"""
from __future__ import annotations

import argparse

from .chunking import Chunk, chunk_text
from .config import Settings, get_settings
from .store import add_chunks, reset_collection


def load_chunks(settings: Settings | None = None) -> list[Chunk]:
    s = settings or get_settings()
    chunks: list[Chunk] = []
    for path in sorted(s.data_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(path.name, text, s.chunk_words, s.chunk_overlap))
    return chunks


def ingest(settings: Settings | None = None, reset: bool = True) -> dict:
    s = settings or get_settings()
    chunks = load_chunks(s)
    if reset:
        reset_collection(s)  # rebuild from scratch so removed docs do not linger
    n = add_chunks(chunks, s)
    return {"documents": len({c.doc_id for c in chunks}), "chunks": n, "chroma_dir": str(s.chroma_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append", action="store_true", help="do not wipe the collection first")
    args = parser.parse_args()
    print(ingest(reset=not args.append))


if __name__ == "__main__":
    main()
