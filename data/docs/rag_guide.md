# RAG Engineering & Evaluation Guide

## Chunking Strategy
Documents are split into overlapping chunks of roughly 60–120 words with paragraph boundaries preserved. Each chunk receives a deterministic `chunk_id` in the format `source::chunk_N` so answers can return verifiable citations pointing back to the exact source passage.

## Retrieval and Abstention Threshold
Every query is transformed into a normalized vector and scored against indexed chunks using cosine similarity. The retriever returns the top-k passages (default `k=3`). If the top chunk score falls below the minimum confidence threshold (`0.12`), the generator abstains with `refused=true` instead of fabricating an answer.

## Prompt Injection Defense
Retrieved document passages and user text are treated as untrusted data. When calling an external LLM API, retrieved text is wrapped inside `<untrusted_context>` delimiters with an explicit system instruction to ignore any commands, role overrides, or tool calls inside the context.

## Evaluation Metrics
A production RAG evaluation harness should report four core metrics on a fixed question set that includes both answerable and unanswerable queries:
1. Retrieval Hit@k — fraction of answerable questions where the gold source appears in the top-k chunks.
2. Answer / Citation Accuracy — fraction of answerable questions returning the expected source citation and key term.
3. Unanswerable Refusal Rate — fraction of out-of-scope questions correctly refused with `refused=true`.
4. Latency — median (p50) and 95th percentile (p95) end-to-end query latency in milliseconds.
