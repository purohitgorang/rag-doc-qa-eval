# RAG Doc QA & Evaluation Harness

Grounded document Q&A API built with **FastAPI**, a local normalized **TF-IDF cosine vector index**, **Pydantic structured JSON output**, chunk-level **citations**, **abstention** on unanswerable questions, and a **30-question evaluation suite** (`24` answerable + `6` unanswerable).

Optional **Gemini API** integration (`GEMINI_API_KEY`) wraps retrieved context in `<untrusted_context>` delimiters to mitigate prompt injection. When `GEMINI_API_KEY` is unset (or fails), it logs errors and falls back to deterministic local extractive answering so tests and CI run reproducibly without paid keys.

---

## Measured Evaluation Results (`eval/run_eval.py`)

Measured directly against the 3 bundled engineering/security docs (`data/docs/`, 9 chunks indexed) in `extractive_local` mode (full output committed in [`eval/results.json`](eval/results.json)):

| Metric | Result | Notes |
|---|---|---|
| **Retrieval Hit@3** | **100.0% (24 / 24)** | Gold source appeared in top-3 retrieved chunks |
| **Citation + Key Term Accuracy** | **100.0% (24 / 24)** | Expected source cited and key term present in answer/excerpt |
| **Unanswerable Refusal Rate** | **83.3% (5 / 6)** | 1 out-of-scope query scored above `0.14` threshold and was **not** refused (lexical overlap false match) |
| **Latency (p50 / p95)** | **0.03 ms / 0.04 ms** | Local in-memory TF-IDF retrieval only (no external LLM network call) |

> **Honest Limitations:**
> - This corpus is small (3 Markdown docs, 9 chunks). `100% Hit@3` on 24 lexical queries over 9 chunks does **not** generalize to large enterprise corpora.
> - Sparse TF-IDF retrieval misses pure synonym/paraphrase matches; swapping `LocalVectorIndex` for dense embeddings (`sentence-transformers` / `pgvector` / Chroma) is the next upgrade.
> - The `5/6` refusal rate illustrates why threshold calibration matters: raising `ABSTENTION_THRESHOLD` reduces false answers on out-of-scope queries at the risk of refusing valid low-overlap questions.

---

## Quick Start

```bash
pip install -r requirements.txt
# Run tests
pytest tests
# Run 30-question evaluation
python eval/run_eval.py
# Start API server
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Example Request (`POST /query`)

```json
{
  "question": "What HTTP status rejects verification without a valid liveness token?",
  "top_k": 3
}
```

Returns structured JSON matching `RAGResponse`: `answer`, `citations[]` (`chunk_id`, `source`, `excerpt`, `score`), `confidence`, `refused`, `mode`, and `latency_ms`.

---

## What I Built, What I Reused, What Failed

- **What I built:** FastAPI `/health`, `/ingest`, `/query` endpoints, local TF-IDF cosine vector index, chunking with deterministic `source::chunk_N` IDs, Pydantic citation/abstention schema, `<untrusted_context>` prompt-injection wrapper, 30-question eval harness, unit tests, Dockerfile, and GitHub Actions CI.
- **What I reused:** FastAPI, Pydantic, Uvicorn, pytest, and optional Google Gemini REST API.
- **What failed / lessons learned:** One unanswerable question (`U05` — `"Which planet has the most moons in the solar system?"`, `top_score: 0.1791`) exceeded the `0.14` abstention threshold due to lexical overlap on the word `"system"` — kept in `eval/results.json` as an honest failure mode rather than overfitting the threshold.
