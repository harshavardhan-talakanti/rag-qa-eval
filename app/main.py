"""FastAPI app.  Run: uvicorn app.main:app --reload"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import get_settings
from .graph import ask
from .store import get_collection

app = FastAPI(title="rag-qa-eval", description="Small RAG QA demo (personal project)")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    doc_id: str
    chunk_id: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    mode: str  # 'extractive' (no key), 'llm', or 'abstain'
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "indexed_chunks": get_collection(s).count(),
        "embed_model": s.embed_model,
        "llm_enabled": s.llm_enabled,
    }


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    if get_collection().count() == 0:
        raise HTTPException(503, "Index is empty. Run `python -m app.ingest` first.")
    state = ask(req.question, k=req.top_k)
    return AskResponse(
        answer=state["answer"],
        mode=state["mode"],
        sources=[Source(**h.__dict__) for h in state["hits"]],
    )
