"""Lightweight local vector retriever (TF-IDF cosine similarity) with JSON persistence."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "with", "what",
    "how", "when", "why", "which", "who", "do", "does", "should", "can", "use",
}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


class LocalVectorIndex:
    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.idf: dict[str, float] = {}
        self.vectors: List[dict[str, float]] = []

    def clear(self) -> None:
        self.chunks = []
        self.idf = {}
        self.vectors = []

    def add_document(self, source: str, content: str, max_words: int = 95) -> int:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        added = 0
        buffer: List[str] = []
        buf_words = 0

        def flush() -> None:
            nonlocal added, buffer, buf_words
            if not buffer:
                return
            chunk_text = " ".join(buffer).strip()
            self.chunks.append(Chunk(chunk_id=f"{source}::chunk_{added}", source=source, text=chunk_text))
            added += 1
            buffer = []
            buf_words = 0

        for para in paragraphs:
            words = para.split()
            if buf_words > 0 and buf_words + len(words) > max_words:
                flush()
            buffer.append(para)
            buf_words += len(words)
        flush()
        return added

    def build(self) -> None:
        n_docs = len(self.chunks)
        if n_docs == 0:
            self.idf = {}
            self.vectors = []
            return
        df: Counter[str] = Counter()
        term_counts: List[Counter[str]] = []
        for chunk in self.chunks:
            tc = Counter(tokenize(chunk.text))
            term_counts.append(tc)
            for term in tc.keys():
                df[term] += 1
        self.idf = {term: math.log((n_docs + 1) / (count + 1)) + 1.0 for term, count in df.items()}
        self.vectors = [self._normalize(tc) for tc in term_counts]

    def _normalize(self, counts: Counter[str]) -> dict[str, float]:
        weights = {term: (1.0 + math.log(cnt)) * self.idf[term] for term, cnt in counts.items() if term in self.idf}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            return {}
        return {term: w / norm for term, w in weights.items()}

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q_vec = self._normalize(Counter(tokenize(query)))
        if not q_vec:
            return []
        scored: List[Tuple[Chunk, float]] = []
        for chunk, d_vec in zip(self.chunks, self.vectors):
            score = sum(q_w * d_vec.get(term, 0.0) for term, q_w in q_vec.items())
            scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def ingest_directory(self, directory: Path) -> int:
        self.clear()
        total_chunks = 0
        for path in sorted(directory.glob("*.md")):
            total_chunks += self.add_document(path.name, path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.txt")):
            total_chunks += self.add_document(path.name, path.read_text(encoding="utf-8"))
        self.build()
        return total_chunks

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [asdict(c) for c in self.chunks],
            "idf": self.idf,
            "vectors": self.vectors,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, path: Path) -> bool:
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**c) for c in data.get("chunks", [])]
        self.idf = data.get("idf", {})
        self.vectors = data.get("vectors", [])
        return True
