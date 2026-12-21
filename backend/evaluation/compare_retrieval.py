"""Retrieval-only comparison of dense vs hybrid strategies.

Runs every question through POST /api/retrieval/search once per strategy and
scores the chunks with the same relevance rule as the evaluation dashboard
(app.services.evaluation.is_chunk_relevant). No LLM generation is involved, so
a full run takes seconds, not minutes.

To match the RAG pipeline, each strategy retrieves --top-k candidates (default
5, like /api/rag/ask) and only the first --context-k (default 3 =
RAG_MAX_CONTEXT_CHUNKS) are scored, which is what the generator would see.

Usage (backend running on :8000, from the backend/ folder):
    python evaluation/compare_retrieval.py
    python evaluation/compare_retrieval.py --questions evaluation/my_questions.json
    python evaluation/compare_retrieval.py --output evaluation/results/retrieval_comparison.json
"""
import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

from app.services.evaluation import is_chunk_relevant  # noqa: E402  (same rule as the dashboard)

STRATEGIES = ["dense", "hybrid"]


def search(base_url, query, strategy, top_k):
    body = json.dumps({"query": query, "top_k": top_k, "strategy": strategy}).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/api/retrieval/search", data=body,
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.perf_counter() - start


def score_case(q, chunks):
    relevant = [is_chunk_relevant(c["text"], q) for c in chunks]
    first = next((i + 1 for i, r in enumerate(relevant) if r), None)
    return {
        "hit": any(relevant),
        "precision_at_k": (sum(relevant) / len(chunks)) if chunks else 0.0,
        "mrr": (1.0 / first) if first else 0.0,
        "relevant": relevant,
    }


def run_strategy(base_url, questions, strategy, top_k, context_k):
    # Warm-up (excluded from timing): loads the embedding model / BM25 index.
    search(base_url, questions[0]["question"], strategy, top_k)

    cases, notes = [], set()
    for q in questions:
        data, latency = search(base_url, q["question"], strategy, top_k)
        if data.get("retrieval_strategy") != strategy:
            notes.add(f"requested {strategy}, backend used {data.get('retrieval_strategy')}: "
                      f"{data.get('retrieval_note')}")
        chunks = data["results"][:context_k]
        case = {
            "id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "latency": latency,
            "returned": len(chunks),
            "chunks": [
                {
                    "page": c["metadata"].get("page"),
                    "chunk_index": c["metadata"].get("chunk_index"),
                    "filename": c["metadata"].get("filename"),
                    "dense_rank": c.get("dense_rank"),
                    "bm25_rank": c.get("bm25_rank"),
                    "score": c["score"],
                }
                for c in chunks
            ],
        }
        if q["answerable"]:
            case.update(score_case(q, chunks))
            for chunk, rel in zip(case["chunks"], case.pop("relevant")):
                chunk["relevant"] = rel
        else:
            case["refused"] = len(chunks) == 0   # retrieval-level refusal: no context returned
        cases.append(case)

    answerable = [c for c in cases if c["answerable"]]
    unanswerable = [c for c in cases if not c["answerable"]]
    latencies = [c["latency"] for c in cases]
    n = len(answerable) or 1
    summary = {
        "strategy": strategy,
        "questions": len(cases),
        "answerable": len(answerable),
        "hit_rate": sum(c["hit"] for c in answerable) / n,
        "precision_at_k": sum(c["precision_at_k"] for c in answerable) / n,
        "mrr": sum(c["mrr"] for c in answerable) / n,
        "unanswerable_no_context": sum(c["refused"] for c in unanswerable),
        "unanswerable": len(unanswerable),
        "avg_latency_ms": 1000 * statistics.mean(latencies),
        "median_latency_ms": 1000 * statistics.median(latencies),
        "notes": sorted(notes),
    }
    return summary, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", default=os.path.join(BACKEND_DIR, "evaluation", "questions.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-k", type=int, default=3)
    parser.add_argument("--output", default=None, help="Optional path to save full JSON results")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)

    try:
        runs = {s: run_strategy(args.base_url, questions, s, args.top_k, args.context_k) for s in STRATEGIES}
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach the backend at {args.base_url}: {e}. Is uvicorn running?")

    d, h = runs["dense"][0], runs["hybrid"][0]
    print(f"\nRetrieval comparison on {d['questions']} questions "
          f"({d['answerable']} answerable), scored at top-{args.context_k} of top-{args.top_k}\n")
    print("| Metric | Dense | Hybrid | Change |")
    print("|---|---:|---:|---:|")
    for key, label, fmt in [
        ("hit_rate", "Retrieval hit rate", "{:.1%}"),
        ("precision_at_k", f"Precision@{args.context_k}", "{:.3f}"),
        ("mrr", "MRR", "{:.3f}"),
        ("avg_latency_ms", "Avg retrieval latency (ms)", "{:.0f}"),
        ("median_latency_ms", "Median retrieval latency (ms)", "{:.0f}"),
    ]:
        delta = h[key] - d[key]
        sign = "+" if delta > 0 else ""
        print(f"| {label} | {fmt.format(d[key])} | {fmt.format(h[key])} | {sign}{fmt.format(delta)} |")
    print(f"| Unanswerable with no context | {d['unanswerable_no_context']}/{d['unanswerable']} "
          f"| {h['unanswerable_no_context']}/{h['unanswerable']} | |")

    print("\nPer-question differences:")
    changed = False
    for dc, hc in zip(runs["dense"][1], runs["hybrid"][1]):
        if dc["answerable"]:
            if (dc["hit"], round(dc["precision_at_k"], 3), dc["mrr"]) != (hc["hit"], round(hc["precision_at_k"], 3), hc["mrr"]):
                changed = True
                print(f"  {dc['id']}: P@K {dc['precision_at_k']:.2f} -> {hc['precision_at_k']:.2f}, "
                      f"MRR {dc['mrr']:.2f} -> {hc['mrr']:.2f}, hit {dc['hit']} -> {hc['hit']}  ({dc['question']})")
        elif dc["refused"] != hc["refused"]:
            changed = True
            print(f"  {dc['id']}: no-context {dc['refused']} -> {hc['refused']}  ({dc['question']})")
    if not changed:
        print("  none - both strategies scored identically on every question.")

    for s in STRATEGIES:
        for note in runs[s][0]["notes"]:
            print(f"\nWARNING ({s}): {note}")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"settings": vars(args),
                       "summary": {s: runs[s][0] for s in STRATEGIES},
                       "cases": {s: runs[s][1] for s in STRATEGIES}}, f, indent=2, ensure_ascii=False)
        print(f"\nSaved full results to {args.output}")


if __name__ == "__main__":
    main()
