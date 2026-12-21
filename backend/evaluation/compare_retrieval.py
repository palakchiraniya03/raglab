"""Retrieval-only comparison of the dense, hybrid and hybrid_rerank strategies.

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
    python evaluation/compare_retrieval.py --strategies dense,hybrid     # subset / other order
    python evaluation/compare_retrieval.py --output evaluation/results/retrieval_comparison.json

hybrid_rerank always reranks the same fixed number of fused hybrid candidates
(settings.RERANK_CANDIDATES, default 10), whatever --top-k is. If the backend
could not rerank and fell back to hybrid, that is counted under "fallbacks" and
reported as a warning; those answers are never presented as reranked.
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

STRATEGIES = ["dense", "hybrid", "hybrid_rerank"]
LABELS = {"dense": "Dense", "hybrid": "Hybrid", "hybrid_rerank": "Hybrid+Rerank"}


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
        "strategy_used": data.get("retrieval_strategy"),
        "rerank_latency": data.get("rerank_latency"),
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
    # Only queries the backend really served with this strategy count as reranked: a
    # fallback to hybrid also reports the time spent trying, but it was not reranked.
    rerank = [c["rerank_latency"] for c in cases
              if c.get("rerank_latency") is not None and c.get("strategy_used") in (None, strategy)]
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
        "reranked_queries": len(rerank),
        "avg_rerank_ms": 1000 * statistics.mean(rerank) if rerank else None,
        "median_rerank_ms": 1000 * statistics.median(rerank) if rerank else None,
        "fallbacks": sum(1 for c in cases if c.get("strategy_used") not in (None, strategy)),
        "by_type": {t: aggregate(cs) for t, cs in by_type.items()},
        "notes": sorted(notes),
    }
    return summary


def _key(case):
    return (case["hit"], round(case["precision_at_k"], 3), case["mrr"])


def compare_pair(base_cases, new_cases):
    """Per-question wins/losses of ``new`` against ``base`` (answerable questions, MRR decides)."""
    out = {"hit_gained": [], "hit_lost": [], "mrr_better": [], "mrr_worse": [], "changed": [],
           "refusal_gained": [], "refusal_lost": []}
    for b, n in zip(base_cases, new_cases):
        if b["answerable"]:
            if n["hit"] and not b["hit"]:
                out["hit_gained"].append(b["id"])
            if b["hit"] and not n["hit"]:
                out["hit_lost"].append(b["id"])
            if n["mrr"] > b["mrr"]:
                out["mrr_better"].append(b["id"])
            elif n["mrr"] < b["mrr"]:
                out["mrr_worse"].append(b["id"])
            if _key(b) != _key(n):
                out["changed"].append((b, n))
        elif n["refused"] and not b["refused"]:
            out["refusal_gained"].append(b["id"])
        elif b["refused"] and not n["refused"]:
            out["refusal_lost"].append(b["id"])
    return out


def sign_test_p(wins, losses):
    """Two-sided exact sign-test p-value (ties excluded)."""
    from math import comb
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def print_report(runs, args):
    names = list(runs)
    first = runs[names[0]][0]
    label = lambda s: LABELS.get(s, s)
    print(f"\nRetrieval comparison on {first['questions']} questions "
          f"({first['answerable']} answerable), scored at top-{args.context_k} of top-{args.top_k}\n")
    print("| Metric | " + " | ".join(label(s) for s in names) + " |")
    print("|---|" + "---:|" * len(names))

    def row(title, fmt, key, absent="-"):
        cells = []
        for s in names:
            v = runs[s][0].get(key)
            cells.append(absent if v is None else fmt.format(v))
        print(f"| {title} | " + " | ".join(cells) + " |")

    row("Retrieval hit rate", "{:.1%}", "hit_rate")
    row(f"Precision@{args.context_k}", "{:.3f}", "precision_at_k")
    row("MRR", "{:.3f}", "mrr")
    row("Avg total retrieval latency (ms)", "{:.0f}", "avg_latency_ms")
    row("Median total retrieval latency (ms)", "{:.0f}", "median_latency_ms")
    row("Avg reranking latency (ms)", "{:.0f}", "avg_rerank_ms")
    row("Median reranking latency (ms)", "{:.0f}", "median_rerank_ms")
    print("| Unanswerable with no context | " + " | ".join(
        f"{runs[s][0]['unanswerable_no_context']}/{runs[s][0]['unanswerable']}" for s in names) + " |")
    print("| Fallbacks (backend used another strategy) | " + " | ".join(
        str(runs[s][0]["fallbacks"]) for s in names) + " |")

    if first["by_type"]:
        print("\nBy question type (hit rate / MRR; n = answerable questions of that type):\n")
        print("| Type | n | " + " | ".join(label(s) for s in names) + " |")
        print("|---|---:|" + "---:|" * len(names))
        for t, m in first["by_type"].items():
            cells = [f"{runs[s][0]['by_type'][t]['hit_rate']:.0%} / {runs[s][0]['by_type'][t]['mrr']:.2f}" for s in names]
            print(f"| {t} | {m['n']} | " + " | ".join(cells) + " |")

    pairs = [(names[i], names[j]) for j in range(1, len(names)) for i in range(j)]
    print("\nPer-question wins and losses (answerable questions; the second strategy vs the first):\n")
    print("| Comparison | hit gained | hit lost | MRR better | MRR worse | unchanged | sign-test p (MRR) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    details = {}
    for base, new in pairs:
        d = compare_pair(runs[base][1], runs[new][1])
        details[(base, new)] = d
        total = runs[base][0]["answerable"]
        unchanged = total - len(d["changed"])
        p = sign_test_p(len(d["mrr_better"]), len(d["mrr_worse"]))
        print(f"| {label(new)} vs {label(base)} | {len(d['hit_gained'])} | {len(d['hit_lost'])} | "
              f"{len(d['mrr_better'])} | {len(d['mrr_worse'])} | {unchanged} | {p:.2f} |")

    for (base, new), d in details.items():
        print(f"\n{label(new)} vs {label(base)} - questions that changed:")
        if not (d["changed"] or d["refusal_gained"] or d["refusal_lost"]):
            print("  none - both strategies scored identically on every question.")
        for b, n in d["changed"]:
            print(f"  {b['id']}: P@K {b['precision_at_k']:.2f} -> {n['precision_at_k']:.2f}, "
                  f"MRR {b['mrr']:.2f} -> {n['mrr']:.2f}, hit {b['hit']} -> {n['hit']}  ({b['question']})")
        for qid in d["refusal_gained"]:
            print(f"  {qid}: no-context False -> True")
        for qid in d["refusal_lost"]:
            print(f"  {qid}: no-context True -> False")

    for s in names:
        for note in runs[s][0]["notes"]:
            print(f"\nWARNING ({s}): {note}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", default=os.path.join(BACKEND_DIR, "evaluation", "questions.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-k", type=int, default=3)
    parser.add_argument("--strategies", default=",".join(STRATEGIES),
                        help="Comma-separated strategies to compare, in report order (default: %(default)s)")
    parser.add_argument("--validate", action="store_true",
                        help="Only check that every evidence passage exists in the indexed documents, then exit")
    parser.add_argument("--output", default=None, help="Optional path to save full JSON results")
    args = parser.parse_args()
    strategies = [x.strip() for x in args.strategies.split(",") if x.strip()]
    unknown = [x for x in strategies if x not in STRATEGIES]
    if unknown or len(strategies) < 2:
        sys.exit(f"--strategies needs at least two of: {', '.join(STRATEGIES)} (got {args.strategies!r})")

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
        runs = run_all(args.base_url, questions, strategies, args.top_k, args.context_k)
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach the backend at {args.base_url}: {e}. Is uvicorn running?")

    print_report(runs, args)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"settings": vars(args),
                       "summary": {s: runs[s][0] for s in strategies},
                       "cases": {s: runs[s][1] for s in strategies}}, f, indent=2, ensure_ascii=False)
        print(f"\nSaved full results to {args.output}")


if __name__ == "__main__":
    main()
