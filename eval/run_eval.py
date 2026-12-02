"""Run the evaluation.  Usage: python -m eval.run_eval [--k 1 3 5] [--no-ingest]

Always computed (no API key needed):
  * retrieval hit-rate@k and MRR (document level)
  * keyword coverage of the generated answer
  * abstention rate on out-of-scope questions
Only computed when OPENAI_API_KEY is set:
  * LLM-as-judge correctness / faithfulness (1-5)
Results are written to results/eval_results.json and results/eval_results.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
from datetime import datetime, timezone
from pathlib import Path

from app.config import ROOT, get_settings
from app.generation import NO_ANSWER, generate
from app.ingest import ingest
from app.store import search

from .judge import judge_answer
from .metrics import hit_at_k, keyword_coverage, mrr, rank_of

QA_PATH = ROOT / "eval" / "qa_set.json"
RESULTS_DIR = ROOT / "results"


def run(ks: list[int], do_ingest: bool = True) -> dict:
    s = get_settings()
    if do_ingest:
        ingest(s)
    qa = json.loads(QA_PATH.read_text())
    max_k = max(ks)
    judge_client = None
    if s.llm_enabled:
        from openai import OpenAI

        judge_client = OpenAI(api_key=s.openai_api_key, base_url=s.openai_base_url)

    per_q, ranks = [], []
    for item in qa["answerable"]:
        hits = search(item["question"], k=max_k, settings=s)
        rank = rank_of(item["expected_source"], [h.doc_id for h in hits])
        ranks.append(rank)
        answer, mode = generate(item["question"], hits[: s.top_k], s)
        row = {
            "id": item["id"],
            "question": item["question"],
            "expected_source": item["expected_source"],
            "retrieved_docs": [h.doc_id for h in hits],
            "rank_of_expected": rank,
            "answer": answer,
            "answer_mode": mode,
            "keyword_coverage": keyword_coverage(answer, item["keywords"]),
        }
        if judge_client is not None:
            context = "\n".join(h.text for h in hits[: s.top_k])
            try:
                row["judge"] = judge_answer(
                    judge_client, s.llm_model, item["question"], item["reference_answer"], answer, context
                )
            except Exception as exc:  # keep going; record the failure
                row["judge"] = None
                row["judge_error"] = type(exc).__name__
        per_q.append(row)

    abstained = 0
    unans_rows = []
    for item in qa["unanswerable"]:
        hits = search(item["question"], k=s.top_k, settings=s)
        answer, mode = generate(item["question"], hits, s)
        ok = answer == NO_ANSWER
        abstained += ok
        unans_rows.append({"id": item["id"], "question": item["question"], "top_score": hits[0].score if hits else None,
                           "answer": answer, "abstained": ok})

    summary = {f"hit@{k}": round(hit_at_k(ranks, k), 4) for k in ks}
    summary["mrr"] = round(mrr(ranks), 4)
    summary["n_answerable"] = len(ranks)
    summary["keyword_coverage_mean"] = round(statistics.mean(r["keyword_coverage"] for r in per_q), 4)
    summary["abstained_on_out_of_scope"] = f"{abstained}/{len(unans_rows)}"

    judged = [r["judge"] for r in per_q if r.get("judge")]
    if judged:
        summary["judge_correctness_mean"] = round(statistics.mean(j["correctness"] for j in judged), 3)
        summary["judge_faithfulness_mean"] = round(statistics.mean(j["faithfulness"] for j in judged), 3)
        summary["judge_n_scored"] = len(judged)

    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "config": {
            "embed_model": s.embed_model, "chunk_words": s.chunk_words, "chunk_overlap": s.chunk_overlap,
            "top_k_for_generation": s.top_k, "min_score": s.min_score,
        },
        "metrics_run": ["hit@k", "mrr", "keyword_coverage", "abstention"] + (["llm_judge"] if judge_client else []),
        "metrics_skipped": [] if judge_client else [
            "llm_judge (correctness/faithfulness): no OPENAI_API_KEY set",
            "ragas: not implemented in this repo",
        ],
        "generation_mode": "llm" if judge_client else "extractive",
        "summary": summary,
        "per_question": per_q,
        "out_of_scope": unans_rows,
    }


def to_markdown(res: dict) -> str:
    sm = res["summary"]
    lines = [
        "# Evaluation results", "",
        f"Run at {res['run_at']} (UTC). Generation mode: **{res['generation_mode']}**. "
        f"Config: `{json.dumps(res['config'])}`", "",
        "## Summary", "", "| Metric | Value |", "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in sm.items()]
    lines += ["", f"Metrics run: {', '.join(res['metrics_run'])}.",
              f"Skipped: {'; '.join(res['metrics_skipped']) or 'none'}.", "",
              "## Per question", "",
              "| id | expected source | rank | top-3 retrieved docs | keyword cov. |", "|---|---|---|---|---|"]
    for r in res["per_question"]:
        top3 = ", ".join(list(dict.fromkeys(r["retrieved_docs"]))[:3])
        lines.append(f"| {r['id']} | {r['expected_source']} | {r['rank_of_expected'] or 'miss'} | {top3} | {r['keyword_coverage']:.2f} |")
    lines += ["", "## Out-of-scope questions (should abstain)", "", "| id | top cosine score | abstained |", "|---|---|---|"]
    lines += [f"| {r['id']} | {r['top_score']:.3f} | {r['abstained']} |" for r in res["out_of_scope"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--no-ingest", action="store_true", help="reuse the existing Chroma index")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = p.parse_args()

    res = run(sorted(args.k), do_ingest=not args.no_ingest)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval_results.json").write_text(json.dumps(res, indent=2))
    (args.out / "eval_results.md").write_text(to_markdown(res))
    print(json.dumps(res["summary"], indent=2))
    print(f"wrote {args.out}/eval_results.json and eval_results.md")


if __name__ == "__main__":
    main()
