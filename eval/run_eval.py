"""Run the 30-question RAG evaluation harness and write measured results to eval/results.json."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.generator import generate_grounded_answer  # noqa: E402
from app.retriever import LocalVectorIndex  # noqa: E402


def main() -> None:
    docs_dir = ROOT / "data" / "docs"
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

    index = LocalVectorIndex()
    chunk_count = index.ingest_directory(docs_dir)

    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    hit_at_3 = 0
    citation_and_term_ok = 0
    refusal_ok = 0
    latencies_ms = []
    details = []

    for q in questions:
        t0 = time.perf_counter()
        retrieved = index.search(q["question"], top_k=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp = generate_grounded_answer(q["question"], retrieved, elapsed_ms)
        latencies_ms.append(resp.latency_ms)

        sources_retrieved = [c.source for c, _ in retrieved]
        sources_cited = [c.source for c in resp.citations]

        if q["answerable"]:
            hit = q["expected_source"] in sources_retrieved
            cited = q["expected_source"] in sources_cited
            term_ok = q["expected_term"].lower() in (resp.answer + " " + " ".join(c.excerpt for c in resp.citations)).lower()
            passed = (not resp.refused) and cited and term_ok
            if hit:
                hit_at_3 += 1
            if passed:
                citation_and_term_ok += 1
            details.append({"id": q["id"], "type": "answerable", "hit_at_3": hit, "cited": cited, "term_ok": term_ok, "refused": resp.refused, "latency_ms": resp.latency_ms})
        else:
            passed = resp.refused is True
            if passed:
                refusal_ok += 1
            details.append({"id": q["id"], "type": "unanswerable", "refused": resp.refused, "top_score": resp.confidence, "latency_ms": resp.latency_ms})

    sorted_lat = sorted(latencies_ms)
    p50 = round(statistics.median(sorted_lat), 3)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    p95 = round(sorted_lat[p95_idx], 3)

    summary = {
        "total_questions": len(questions),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "chunks_indexed": chunk_count,
        "retrieval_hit_at_3_pct": round(hit_at_3 / len(answerable) * 100, 1),
        "answer_citation_accuracy_pct": round(citation_and_term_ok / len(answerable) * 100, 1),
        "unanswerable_refusal_rate_pct": round(refusal_ok / len(unanswerable) * 100, 1),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "details": details,
    }

    out_path = ROOT / "eval" / "results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 64)
    print("  RAG DOC QA - 30-QUESTION EVALUATION RESULTS (MEASURED)")
    print("=" * 64)
    print(f"  Chunks indexed:              {chunk_count}")
    print(f"  Answerable questions:        {len(answerable)}")
    print(f"  Unanswerable questions:      {len(unanswerable)}")
    print(f"  Retrieval Hit@3:             {summary['retrieval_hit_at_3_pct']}% ({hit_at_3}/{len(answerable)})")
    print(f"  Citation + Term Accuracy:    {summary['answer_citation_accuracy_pct']}% ({citation_and_term_ok}/{len(answerable)})")
    print(f"  Unanswerable Refusal Rate:   {summary['unanswerable_refusal_rate_pct']}% ({refusal_ok}/{len(unanswerable)})")
    print(f"  Latency p50 / p95:           {p50} ms / {p95} ms")
    print("=" * 64)
    print(f"[+] Saved to {out_path}")


if __name__ == "__main__":
    main()
