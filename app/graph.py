"""LangGraph pipeline: retrieve -> generate (a two-node graph)."""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from .config import get_settings
from .generation import generate
from .store import Hit, search


class RAGState(TypedDict, total=False):
    question: str
    k: int
    hits: list[Hit]
    answer: str
    mode: str


def retrieve_node(state: RAGState) -> dict:
    return {"hits": search(state["question"], k=state.get("k"))}


def generate_node(state: RAGState) -> dict:
    answer, mode = generate(state["question"], state["hits"], get_settings())
    return {"answer": answer, "mode": mode}


def build_graph():
    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


_graph = None


def ask(question: str, k: int | None = None) -> RAGState:
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph.invoke({"question": question, "k": k or get_settings().top_k})
