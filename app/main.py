"""FastAPI server for grounded document Q&A with citations and abstention."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
import hmac

from app.generator import RAGResponse, generate_grounded_answer
from app.retriever import LocalVectorIndex

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "data" / "docs"
INDEX_PATH = BASE_DIR / "data" / "index.json"

app = FastAPI(
    title="RAG Doc QA & Eval API",
    description="Grounded document Q&A with structured JSON output, chunk citations, abstention, and 30-question eval.",
    version="1.0.0",
)

index = LocalVectorIndex()
if not index.load(INDEX_PATH) and DOCS_DIR.is_dir():
    index.ingest_directory(DOCS_DIR)


class IngestRequest(BaseModel):
    source: str = Field(..., min_length=1, max_length=100)
    content: str = Field(..., min_length=10, max_length=20000)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=5)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_indexed": len(index.chunks),
        "llm_mode": "gemini" if os.getenv("GEMINI_API_KEY") else "extractive_local",
    }


@app.post("/ingest")
def ingest(req: IngestRequest, x_ingest_key: Optional[str] = Header(default=None)):
    # Simple API-key check so random callers can't overwrite the local index
    expected_key = os.getenv("INGEST_API_KEY", "").strip()
    if expected_key:
        if not x_ingest_key or not hmac.compare_digest(x_ingest_key.strip(), expected_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Ingest-Key.")
    safe_source = Path(req.source).name
    added = index.add_document(safe_source, req.content)
    index.build()
    index.save(INDEX_PATH)
    return {"status": "ingested", "source": safe_source, "chunks_added": added, "total_chunks": len(index.chunks)}


@app.post("/query", response_model=RAGResponse)
def query(req: QueryRequest):
    if not index.chunks:
        raise HTTPException(status_code=503, detail="No documents indexed.")
    t0 = time.perf_counter()
    retrieved = index.search(req.question, top_k=req.top_k)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return generate_grounded_answer(req.question, retrieved, latency_ms)
