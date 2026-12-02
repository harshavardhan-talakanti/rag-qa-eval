# rag-qa-eval: a small RAG shopping-assistant Q&A app with an evaluation harness

> **Personal project.** I built this on my own time to practise retrieval-augmented generation (RAG) and, more importantly, how to *measure* it. It is **not** work for any employer or client, and it uses **no proprietary data**.
> **All data is synthetic.** The store ("Maple & Pine Outfitters"), the eyewear line ("ClearView"), every product, price and policy in `data/` was written by me for this demo. None of it describes a real company.

The domain is a retail / fashion / eyewear shopping assistant: customers ask about returns, shipping, size and fit, styling, fabric care, product details, glasses frames and lenses, and AR virtual try-on. The app retrieves the most relevant passages from a small document set and answers from them, and an evaluation script measures how well retrieval works.

It runs **with no API key**. If you add an `OPENAI_API_KEY`, answers are written by an LLM and the eval adds LLM-as-judge scores.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Indexing: python -m app.ingest"]
        D["data/*.md<br/>17 synthetic docs"] --> C["Chunker<br/>120 words, 20 overlap"]
        C --> E1["Embeddings<br/>fastembed BGE-small, local"]
        E1 --> V[("Chroma<br/>persistent, cosine")]
    end
    subgraph Query["Query: POST /ask (LangGraph: retrieve then generate)"]
        Q["Question"] --> E2["Embed question"]
        E2 --> R["retrieve node<br/>top-k chunks"]
        V --> R
        R --> G{"best score >= MIN_SCORE?"}
        G -- no --> A0["'I couldn't find that'"]
        G -- yes, no API key --> A1["Extractive answer<br/>best sentences from chunks"]
        G -- yes, key set --> A2["LLM answer<br/>grounded in chunks"]
    end
    subgraph Eval["Evaluation: python -m eval.run_eval"]
        QA["eval/qa_set.json<br/>26 + 4 hand-written questions"] --> R
        R --> M["hit@k, MRR, keyword coverage,<br/>abstention, optional LLM judge"]
        M --> RES["results/*.json + *.md"]
    end
```

## Quickstart

Developed and tested on Python 3.13 only. The first run downloads a small embedding model (tens of MB) once (needs internet), then everything is local.

```bash
git clone https://github.com/harshavardhan-talakanti/rag-qa-eval.git
cd rag-qa-eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m app.ingest                       # build the Chroma index from data/
uvicorn app.main:app --port 8000           # start the API
```

In another terminal:

```bash
curl localhost:8000/health
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Is delivery free for a 60 dollar order?"}'
```

The response contains the `answer`, the `mode` (`extractive`, `llm` or `abstain`) and the retrieved `sources` with cosine scores. Interactive docs are at `http://localhost:8000/docs`.

Optional: `cp .env.example .env` and set `OPENAI_API_KEY` to switch on LLM answers.

Tests: `python -m pytest -q`.

Docker: `docker build -t rag-qa-eval . && docker run -p 8000:8000 rag-qa-eval` (see the note under "What did not run").

## How to run the evaluation

```bash
python -m eval.run_eval            # re-ingests, then scores; writes results/eval_results.{json,md}
python -m eval.run_eval --k 1 3 5  # choose which k values to report
```

`eval/qa_set.json` holds 26 hand-written answerable questions, each with the one document that should be retrieved, plus 4 out-of-scope questions the app should refuse. I wrote the questions from the documents before running any evaluation. Many are deliberately phrased differently from the document text (for example "send back a sweater" for "returned").

## Results

Everything below is copied from `results/eval_results.md`, produced by a real run on the Python 3.13 / CPU-only machine where I built the project, with the default settings (`BAAI/bge-small-en-v1.5`, 120-word chunks, 20-word overlap, no API key, extractive answers). Retrieval is scored at the **document** level: chunks are collapsed to the ranked list of unique documents.

| Metric | Value | Meaning |
|---|---|---|
| hit@1 | 0.9615 (25 of 26) | expected document ranked first |
| hit@3 | 1.0000 | expected document in top 3 |
| hit@5 | 1.0000 | expected document in top 5 |
| MRR | 0.9808 | mean of 1/rank of the expected document |
| keyword coverage (mean) | 0.8397 | share of hand-picked key terms found in the extractive answer |
| abstained on out-of-scope | 3 of 4 | app said "I couldn't find that" |

**Which metrics ran:** hit@k, MRR, keyword coverage and abstention. All four need no API key.

**Which did not run, and why:**
- **LLM-as-judge correctness / faithfulness:** the code is written and unit-tested with a fake client, but it only runs when `OPENAI_API_KEY` is set. No key was available, so there are no judge scores in this repo.
- **RAGAS:** not implemented. I wrote a small judge of my own instead. Adding RAGAS is on the improvement list.
- LLM answer generation was likewise only tested with a fake client, never against a real model.

**Reading these numbers honestly:**
- The only retrieval miss at rank 1 was the question "Is delivery free for a 60 dollar order?": the returns policy (which also mentions free shipping) ranked first and the shipping policy second.
- The scores are high partly because the corpus is small (17 documents, 30 chunks) and each document covers a clearly different topic. This is a demo-sized benchmark, not evidence that it would score this well on a large real catalog.
- 26 questions is a tiny sample, so one question moves hit@1 by almost 4 points. There are no confidence intervals.
- The no-answer threshold (`MIN_SCORE=0.5`) was my starting default. After I saw that out-of-scope questions scored about 0.41 to 0.49, I kept it as is. It is therefore not calibrated on held-out data. The out-of-scope question "How do I bake sourdough bread?" only just abstained (0.494 against the 0.5 threshold). The question "Do you sell hiking boots in size 12?" scored 0.59, so the app tried to answer instead of saying the catalog has no such product. The abstention result is real but fragile.
- Keyword coverage is a crude proxy: it checks whether certain words appear and cannot tell if the answer is actually right. The extractive answerer picks sentences by similarity and sometimes picks the wrong ones even when the right document was retrieved (for example the glasses-measurement question returned the right document but included an unrelated sentence).
- One change was made after I first looked at example answers: document headings were appearing inside extractive answers, so I moved the heading out of the chunk body and prepend it only to the text that is embedded. Retrieval numbers were unchanged by that change (hit@1 0.9615, MRR 0.9808 before and after); keyword coverage rose from 0.80 to 0.84 and abstention from 2 of 4 to 3 of 4.

Demo GIF: *not recorded yet. Placeholder only; no fake media is included.*

## How it works (plain words)

1. **Ingest.** Each document in `data/` is cut into chunks of about 120 words. The document title is attached to each chunk. Each chunk is turned into a list of 384 numbers (an embedding) by a small model that runs on the CPU. Chunks and numbers are saved in Chroma, a vector database that stores everything in a local folder.
2. **Ask.** The question is turned into numbers the same way. Chroma returns the chunks whose numbers are closest (cosine similarity). A small LangGraph graph runs two steps: *retrieve*, then *generate*.
3. **Answer.** If even the best chunk is not similar enough, the app says it doesn't know. Otherwise, without an API key, it returns the two sentences from the retrieved chunks that are most similar to the question. This can never invent facts, but it can read awkwardly. With a key, an LLM writes the answer using only the retrieved chunks.
4. **Evaluate.** For each hand-written question I know which document should come back. The harness checks where that document landed in the ranking, and averages that over all questions.

## Project layout

```
app/        FastAPI app (main.py), config, chunking, embeddings, Chroma store,
            ingestion, answer generation, LangGraph pipeline (graph.py)
data/       17 synthetic markdown documents (policies, fit guides, style guides,
            product entries, eyewear guides)
eval/       qa_set.json, metrics.py, judge.py (optional), run_eval.py
results/    eval_results.json and eval_results.md from the real run
tests/      18 pytest tests
LEARN.md    plain-words explanation of every part, for interview prep
```

## What I'd improve

- Add a reranker (cross-encoder) and hybrid search (BM25 plus vectors) so exact things like SKU numbers and sizes are matched reliably.
- Score at chunk level as well as document level, and add recall@k for questions that need more than one document.
- Make the no-answer threshold calibrated on a separate validation set, and handle "in-domain but not in the catalog" questions such as the hiking-boots example.
- Run the LLM path with a real key and report judge scores, then add RAGAS (faithfulness, answer relevancy, context precision) and compare against the keyword metric.
- Grow the question set to a few hundred, including multi-document questions, typos and adversarial inputs, and report confidence intervals.
- Add safety tests: prompt-injection documents in the index, PII leakage checks, and checks that the assistant doesn't pressure customers or guess body shape.
- Replace the synthetic documents with a larger synthetic catalog, and add an image/AR angle (for example frame-fit estimation from face landmarks).
- Streaming responses, request logging without storing personal data, and CI that runs the tests.

## What did not run

- The `Dockerfile` has not been built or run: the machine used for development had no Docker. It follows a standard pattern but is untested.
- Nothing has been pushed from the development machine; commits are local until pushed.
