"""Split documents into overlapping, paragraph-aware chunks."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str  # source file name, used as the "expected source" in evaluation
    index: int  # position of the chunk inside its document
    text: str
    title: str = ""  # the document's "# heading", if any

    @property
    def embed_text(self) -> str:
        """Text that gets embedded: the title is prepended so every chunk keeps its topic."""
        return f"{self.title}. {self.text}" if self.title else self.text

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}::{self.index}"


def chunk_text(doc_id: str, text: str, max_words: int = 120, overlap: int = 20) -> list[Chunk]:
    """Pack whole paragraphs into chunks of at most ``max_words`` words.

    A paragraph longer than ``max_words`` is split by words. When a new chunk
    starts, the last ``overlap`` words of the previous chunk are repeated so
    sentences on the boundary are not lost.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be >= 0 and < max_words")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    title = ""
    if paragraphs and paragraphs[0].startswith("# "):
        title = paragraphs.pop(0)[2:].strip()  # keep the heading out of the body text
    pieces: list[list[str]] = []  # each piece is a list of words, <= max_words
    for para in paragraphs:
        words = para.split()
        step = max_words - overlap
        if len(words) <= max_words:
            pieces.append(words)
        else:
            for start in range(0, len(words), step):
                pieces.append(words[start : start + max_words])
                if start + max_words >= len(words):
                    break

    chunks: list[list[str]] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(current) + len(piece) > max_words:
            chunks.append(current)
            current = current[-overlap:] if overlap else []
            # if the overlap plus the new piece is still too long, drop the overlap
            if len(current) + len(piece) > max_words:
                current = []
        current = current + piece
    if current:
        chunks.append(current)

    return [Chunk(doc_id, i, " ".join(words), title) for i, words in enumerate(chunks)]
