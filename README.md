# Simple RAG Doc Q&A (Student Project)

A small, easy-to-read FastAPI project I built to learn how **RAG (Retrieval-Augmented Generation)** works end-to-end:

1. Split Markdown docs into small paragraphs (**chunks**).
2. Search them using simple **TF-IDF word matching** (cosine similarity).
3. If the best match is too weak (`< 0.14`), **say "I don't know"** instead of making something up.
4. Otherwise return a short answer + **citations** pointing to the exact chunk.
5. Optionally pass the chunks to **Gemini** if `GEMINI_API_KEY` is set.

Everything is kept intentionally small so you can read the entire codebase in 10 minutes.

---

## Real 30-Question Check (`eval/results.json`)

I tested it on 3 small Markdown files (`9` chunks) using `eval/questions.json` (`24` questions inside the docs + `6` unrelated trick questions):

| Check | Result | Plain Meaning |
|---|---|---|
| **Right doc in top 3 (Hit@3)** | `24 / 24` (`100%`) | Found the right file for all 24 in-doc questions |
| **Cited + key term present** | `24 / 24` (`100%`) | Returned the matching passage and expected word |
| **Refused unrelated questions** | `5 / 6` (`83.3%`) | Caught 5 trick questions; missed **`U05`** (*"solar system"*) because the word `"system"` was in the docs (`score 0.1791 > 0.14`) |
| **Search speed (p50 / p95)** | `0.03 ms / 0.04 ms` | In-memory TF-IDF only (no LLM network call) |

---

## How to Run (3 Commands)

```bash
pip install -r requirements.txt
pytest tests
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to try `POST /query` in the browser.

Optional env vars (see `.env.example`):
- `GEMINI_API_KEY` — leave blank for local extractive mode, or add a key to use Gemini.
- `INGEST_API_KEY` — if set, `POST /ingest` requires matching `X-Ingest-Key` header.
- `ABSTENTION_THRESHOLD` — default `0.14`.

---

## Files in This Repo (Simple Map)

- `app/retriever.py` — chops docs into chunks and scores matches with TF-IDF.
- `app/generator.py` — refuses weak matches, builds citations, calls Gemini or picks the best matching sentence.
- `app/main.py` — 3 FastAPI routes: `/health`, `/ingest`, `/query`.
- `data/docs/` — 3 short Markdown notes used as the sample knowledge base.
- `eval/` — 30 test questions, grading script (`run_eval.py`), and saved results (`results.json`).
- `tests/test_rag.py` — 4 basic pytest checks.

---

## Honest Limitations

- This is a **learning baseline**, not a production RAG system.
- Uses **TF-IDF** (word overlap), not neural embeddings — so it misses synonyms and got fooled by `"system"` in `U05`.
- Only tested on 3 small docs (`9` chunks).
