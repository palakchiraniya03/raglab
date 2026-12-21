"""Retrieval-only comparison of dense vs hybrid strategies.

Runs every question through POST /api/retrieval/search once per strategy and
scores the returned chunks. No LLM generation is involved, so a full run takes
seconds, not minutes.

Two question formats are supported:

* Legacy (evaluation/questions.json): relevance = the chunk contains the
  question's primary expected term (same rule as the evaluation dashboard).
* Evidence format (e.g. evaluation/benchmark/questions_pilot.json): each
  answerable question lists ``evidence`` passages ``{"document", "text"}``. A
  chunk is relevant if it comes from that document and contains the passage
  (whitespace/case/Unicode-normalised). Evidence does not depend on chunk ids,
  page numbers or chunk size. Optional ``type`` fields give a per-type breakdown.

To match the RAG pipeline, each strategy retrieves --top-k candidates (default
5, like /api/rag/ask) and only the first --context-k (default 3 =
RAG_MAX_CONTEXT_CHUNKS) are scored, which is what the generator would see.

Usage (backend running on :8000, from the backend/ folder):
    python evaluation/compare_retrieval.py
    python evaluation/compare_retrieval.py --questions evaluation/benchmark/questions_pilot.json --validate
    python evaluation/compare_retrieval.py --questions evaluation/benchmark/questions_pilot.json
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
from collections import OrderedDict

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

from app.services.evaluation import is_chunk_relevant, normalize_text  # noqa: E402  (same normalisation as the dashboard)

STRATEGIES = ["dense", "hybrid"]


def http_json(url, body=None, timeout=120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search(base_url, query, strategy, top_k):
    start = time.perf_counter()
    data = http_json(f"{base_url}/api/retrieval/search",
                     {"query": query, "top_k": top_k, "strategy": strategy})
    return data, time.perf_counter() - start


# ------------------------------------------------------------------ relevance

def evidence_matches(evidence, filename, text):
    """True if ``text`` (from ``filename``) contains any evidence passage for that document."""
    norm_text = normalize_text(text)
    for item in evidence:
        document = item.get("document")
        if document not in (None, filename):
            continue
        if normalize_text(item["text"]) in norm_text:
            return True
    return False


def chunk_is_relevant(q, chunk):
    """Relevance of one retrieved result (a /retrieval/search result dict) for question q."""
    if q.get("evidence"):
        return evidence_matches(q["evidence"], chunk["metadata"].get("filename"), chunk["text"])
    return is_chunk_relevant(chunk["text"], q)


def score_case(q, chunks):
    relevant = [chunk_is_relevant(q, c) for c in chunks]
    first = next((i + 1 for i, r in enumerate(relevant) if r), None)
    return {
        "hit": any(relevant),
        "precision_at_k": (sum(relevant) / len(chunks)) if chunks else 0.0,
        "mrr": (1.0 / first) if first else 0.0,
        "relevant": relevant,
    }


# ----------------------------------------------------------------- validation

def validate_evidence(base_url, questions):
    """Check every evidence passage exists in the named document of the live knowledge base.

    Returns a list of problem strings (empty = benchmark is consistent with the index).
    """
    documents = http_json(f"{base_url}/api/documents")
    ids_by_name = {}
    for doc in documents:
        ids_by_name.setdefault(doc["filename"], []).append(doc["document_id"])

    chunk_text = {}   # filename -> list of normalised chunk texts
    problems = []
    for q in questions:
        if q["answerable"] and not q.get("evidence") and "expected_terms" not in q:
            problems.append(f"{q['id']}: answerable question has no evidence")
        for item in q.get("evidence", []):
            name = item.get("document")
            if name not in ids_by_name:
                problems.append(f"{q['id']}: document '{name}' is not in the knowledge base")
                continue
            if name not in chunk_text:
                chunk_text[name] = [
                    normalize_text(c["text"])
                    for doc_id in ids_by_name[name]
                    for c in http_json(f"{base_url}/api/documents/{doc_id}/chunks")
                ]
            if not any(normalize_text(item["text"]) in t for t in chunk_text[name]):
                problems.append(f"{q['id']}: evidence not found in any chunk of '{name}': {item['text']!r}")
    return problems


# ---------------------------------------------------------------------- runs

def build_case(q, data, latency, context_k):
    chunks = data["results"][:context_k]
    case = {
        "id": q["id"],
        "type": q.get("type"),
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
    return case


def run_all(base_url, questions, strategies, top_k, context_k):
    """Run every strategy on every question, interleaved.

    Strategies alternate per question (and swap who goes first on every other
    question), so drift in machine load or caching affects them equally; running
    one strategy's whole question set after the other made latency differences
    meaningless. Returns {strategy: (summary, cases)}.
    """
    for strategy in strategies:  # warm-up (excluded from timing): loads the model / BM25 index
        search(base_url, questions[0]["question"], strategy, top_k)

    cases = {s: [] for s in strategies}
    notes = {s: set() for s in strategies}
    for i, q in enumerate(questions):
        order = strategies if i % 2 == 0 else list(reversed(strategies))
        for strategy in order:
            data, latency = search(base_url, q["question"], strategy, top_k)
            if data.get("retrieval_strategy") != strategy:
                notes[strategy].add(f"requested {strategy}, backend used {data.get('retrieval_strategy')}: "
                                    f"{data.get('retrieval_note')}")
            cases[strategy].append(build_case(q, data, latency, context_k))

    return {s: (summarize(s, cases[s], notes[s]), cases[s]) for s in strategies}


def aggregate(answerable):
    n = len(answerable) or 1
    return {
        "n": len(answerable),
        "hit_rate": sum(c["hit"] for c in answerable) / n,
        "precision_at_k": sum(c["precision_at_k"] for c in answerable) / n,
        "mrr": sum(c["mrr"] for c in answerable) / n,
    }


def summarize(strategy, cases, notes):
    answerable = [c for c in cases if c["answerable"]]
    unanswerable = [c for c in cases if not c["answerable"]]
    latencies = [c["latency"] for c in cases]
    by_type = OrderedDict()
    for c in answerable:
        if c.get("type"):
            by_type.setdefault(c["type"], []).append(c)
    summary = {
        "strategy": strategy,
        "questions": len(cases),
        "answerable": len(answerable),
        **{k: v for k, v in aggregate(answerable).items() if k != "n"},
        "unanswerable_no_context": sum(c["refused"] for c in unanswerable),
        "unanswerable": len(unanswerable),
        "avg_latency_ms": 1000 * statistics.mean(latencies),
        "median_latency_ms": 1000 * statistics.median(latencies),
        "by_type": {t: aggregate(cs) for t, cs in by_type.items()},
        "notes": sorted(notes),
    }
    return summary


def print_report(runs, args):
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

    if d["by_type"]:
        print("\nBy question type (n = answerable questions of that type):\n")
        print("| Type | n | Dense hit | Hybrid hit | Dense MRR | Hybrid MRR | Dense P@K | Hybrid P@K |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for t, dm in d["by_type"].items():
            hm = h["by_type"][t]
            print(f"| {t} | {dm['n']} | {dm['hit_rate']:.0%} | {hm['hit_rate']:.0%} | {dm['mrr']:.2f} | "
                  f"{hm['mrr']:.2f} | {dm['precision_at_k']:.2f} | {hm['precision_at_k']:.2f} |")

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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", default=os.path.join(BACKEND_DIR, "evaluation", "questions.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-k", type=int, default=3)
    parser.add_argument("--validate", action="store_true",
                        help="Only check that every evidence passage exists in the indexed documents, then exit")
    parser.add_argument("--output", default=None, help="Optional path to save full JSON results")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)

    try:
        if args.validate:
            problems = validate_evidence(args.base_url, questions)
            if problems:
                print(f"{len(problems)} problem(s) found:")
                for p in problems:
                    print(f"  - {p}")
                sys.exit(1)
            evidence_count = sum(len(q.get("evidence", [])) for q in questions)
            print(f"OK: {evidence_count} evidence passages for {len(questions)} questions all found in the indexed documents.")
            return
        runs = run_all(args.base_url, questions, STRATEGIES, args.top_k, args.context_k)
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach the backend at {args.base_url}: {e}. Is uvicorn running?")

    print_report(runs, args)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"settings": vars(args),
                       "summary": {s: runs[s][0] for s in STRATEGIES},
                       "cases": {s: runs[s][1] for s in STRATEGIES}}, f, indent=2, ensure_ascii=False)
        print(f"\nSaved full results to {args.output}")


if __name__ == "__main__":
    main()
