# LEARN.md: what each part does and how to talk about it

A plain-words guide for interview prep. (Personal project, synthetic data only. See README.)

## The one-sentence pitch
"I built a small retrieval-augmented question-answering app for a synthetic retail and eyewear shopping assistant, and an evaluation harness that measures retrieval quality with hit-rate@k and MRR, runs with no paid API key, and adds LLM-as-judge scoring when a key is present."

## Files and parts

| Part | What it does | Talking point |
|---|---|---|
| `data/*.md` | 17 short synthetic documents: policies, fit guides, style guides, product entries, eyewear guides | Written by me, so there is no proprietary data and I know the true source of every answer. |
| `app/chunking.py` | Cuts documents into ~120-word chunks with 20 words of overlap, packing whole paragraphs when possible | **Chunking:** too small loses context, too big blurs topics. Overlap protects sentences on a boundary. I attach the title to the embedded text so each chunk remembers its topic. |
| `app/embeddings.py` | Turns text into 384-number vectors using a local model (BGE-small via fastembed) | **Embeddings:** vectors where similar meaning means similar direction. Local means free and no key. Same model must embed documents and questions. |
| `app/store.py` | Saves and searches vectors in Chroma on disk, ranked by cosine similarity | **Vector search:** find the nearest vectors instead of matching keywords. Chroma uses an HNSW graph index for fast approximate search. |
| `app/ingest.py` | Reads `data/`, chunks, embeds, writes to Chroma | Rebuilds the index from scratch each run so the index never drifts from the files. |
| `app/graph.py` | A two-node LangGraph: retrieve, then generate | Kept deliberately simple. LangGraph earns its place once you add steps like query rewriting, reranking or tool calls. |
| `app/generation.py` | Chooses how to answer: abstain, extractive, or LLM | **Grounding:** the LLM prompt says "only use the context" and treats context as untrusted (prompt-injection awareness). The extractive path copies sentences, so it cannot hallucinate. The threshold lets it say "I don't know". |
| `app/main.py` | FastAPI with `/health` and `/ask` | Returns the sources and scores with every answer so a human can check them. |
| `eval/qa_set.json` | 26 hand-written questions with the expected source document, plus 4 out-of-scope questions | Written before the first eval run. Paraphrased on purpose so the test isn't just keyword matching. |
| `eval/metrics.py` | hit@k, MRR, keyword coverage | Simple, pure functions, unit-tested against hand-computed values. |
| `eval/judge.py` | LLM-as-judge prompt and parser (key needed) | Scores correctness and faithfulness 1 to 5 as JSON. Judges are biased (length, style, order), so use them to compare versions, not as absolute truth. |
| `eval/run_eval.py` | Runs everything and writes `results/` | Records what ran and what was skipped, so results can't be over-claimed. |
| `tests/` | 18 pytest tests: chunking, metrics, API, abstention, LLM path with a fake client | The LLM path is tested without a key by passing in a fake client. |
| `Dockerfile` | Builds an image with the index prebuilt | Untested here because the dev machine had no Docker. Say so if asked. |

## Concepts to be able to explain

**Why evaluate RAG at all?** A RAG answer can look fluent and still be wrong. Failures come from two places: retrieval (wrong chunks) and generation (wrong use of the chunks). Evaluating them separately shows which to fix. Without numbers, every change (new chunk size, new embedding model) is guesswork. Evaluation also works as a regression test.

**Chunking.** Splitting text so each piece fits in the model and stays about one topic. Trade-off: small chunks are precise but lack context, large chunks have context but dilute the vector. Overlap helps boundary sentences. In this project: 120 words, 20 overlap.

**Embeddings.** A neural network maps text to a vector. "Return a jumper" and "send back a sweater" land near each other even though they share few words.

**Vector search and cosine similarity.** Compare the angle between the query vector and each chunk vector. 1.0 means the same direction. Real databases use approximate indexes (HNSW) to avoid comparing against every vector.

**Hit-rate@k vs MRR.**
- hit@k: did the right document show up anywhere in the top k? (yes/no per question, averaged)
- MRR: how high did it rank? Score is 1/rank: rank 1 gives 1.0, rank 2 gives 0.5, rank 4 gives 0.25, a miss gives 0.
- Same hit@3 can hide different MRR. A retriever that always puts the right document third has hit@3 of 1.0 but MRR of 0.33. Rerankers mostly improve MRR.
- In this project, the real numbers were hit@1 0.96, hit@3 1.0 and MRR 0.98 on 26 questions. Be honest that this is a small, easy, synthetic corpus.

**Document-level scoring.** Several chunks can come from one document, so I collapse the ranked chunks to unique documents before computing the rank. Otherwise two chunks from the right document would push it down incorrectly.

**Abstention.** A trustworthy assistant says "I don't know" when the corpus lacks the answer. I measure it with 4 out-of-scope questions (3 of 4 correct). The miss ("Do you sell hiking boots in size 12?") is a good example of an in-domain question the corpus cannot answer, which is hard for similarity thresholds.

**Extractive vs generative answers.** Extractive: pick existing sentences, safe but clunky. Generative: an LLM writes fluent text, but it can hallucinate, so you need grounding instructions and faithfulness checks.

**LLM-as-judge.** A strong model grades answers against a reference and the context. Cheap and scalable, but biased and noisy, so spot-check against human labels.

**Limits I should volunteer.** Tiny question set. Synthetic documents. Threshold not calibrated on held-out data. Keyword coverage is a weak proxy. LLM path and Docker image were not run end to end against real services.

## Likely follow-up questions
- *How would you scale this?* Server-side vector DB (pgvector, Qdrant), batch embedding, hybrid search, a reranker, caching.
- *How would you test for prompt injection?* Add a poisoned document to a test index, measure how often answers follow its instructions.
- *How would you evaluate fairness or safety?* Add test questions probing for body-shape or demographic guessing, PII leakage and pressure tactics, and track them as a regression suite.
- *Why LangGraph for two nodes?* Honest answer: it is more than needed today, but the graph makes it easy to add branches like a query rewrite or a reranking step.
