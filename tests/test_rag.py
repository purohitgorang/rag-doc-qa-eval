"""Unit tests for the FastAPI RAG API."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["chunks_indexed"] > 0


def test_query_returns_structured_citation():
    r = client.post("/query", json={"question": "What HTTP status rejects verification without a valid liveness token?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert len(body["citations"]) >= 1
    assert body["citations"][0]["source"] == "security_handbook.md"
    assert "chunk_id" in body["citations"][0]


def test_query_refuses_unanswerable_question():
    r = client.post("/query", json={"question": "What is the recipe for chocolate chip cookies?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is True
    assert body["citations"] == []


def test_query_enforces_length_limit():
    r = client.post("/query", json={"question": "a" * 1200})
    assert r.status_code == 422


def test_ingest_rejects_wrong_key_when_configured(monkeypatch):
    monkeypatch.setenv("INGEST_API_KEY", "secret123")
    r = client.post("/ingest", json={"source": "note.md", "content": "Hello world test content for ingestion."})
    assert r.status_code == 401
