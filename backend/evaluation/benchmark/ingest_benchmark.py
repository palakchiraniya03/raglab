"""Ingest the benchmark documents into a RUNNING backend.

Start the backend with a separate collection and BM25 index so your personal
knowledge base is never touched (set these in the terminal, not in .env):

    # PowerShell, from backend/ (stop any other backend first: local Qdrant is single-process)
    $env:QDRANT_COLLECTION = "raglab_benchmark"
    $env:BM25_INDEX_PATH   = "bm25_index/benchmark_index.json"
    .\\venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000

Then, from backend/:

    python evaluation/benchmark/ingest_benchmark.py

Already-indexed files are detected by content hash and skipped, so re-running is safe.
"""
import argparse
import os
import sys
import time

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--docs", default=os.path.join(HERE, "docs"))
    args = parser.parse_args()

    # SOURCES.md documents provenance and licences; it is not benchmark content.
    files = sorted(f for f in os.listdir(args.docs)
                   if os.path.splitext(f)[1].lower() in SUPPORTED and f != "SOURCES.md")
    if not files:
        sys.exit(f"No supported documents found in {args.docs}")

    try:
        before = httpx.get(f"{args.base_url}/api/documents", timeout=30).json()
    except httpx.HTTPError as e:
        sys.exit(f"Could not reach the backend at {args.base_url}: {e}")
    if before and not all(d["filename"] in files for d in before):
        others = sorted({d["filename"] for d in before} - set(files))
        sys.exit("This backend already contains other documents (" + ", ".join(others[:5]) +
                 "). Refusing to mix the benchmark into a personal knowledge base.\n"
                 "Restart the backend with QDRANT_COLLECTION=raglab_benchmark (see this file's docstring).")

    for name in files:
        path = os.path.join(args.docs, name)
        start = time.time()
        with open(path, "rb") as f:
            response = httpx.post(f"{args.base_url}/api/documents/ingest",
                                  files={"file": (name, f, "application/octet-stream")}, timeout=1800)
        if response.status_code != 200:
            sys.exit(f"{name}: ingestion failed ({response.status_code}): {response.text[:300]}")
        data = response.json()
        state = "already indexed" if data.get("already_indexed") else f"indexed in {time.time() - start:.0f}s"
        print(f"{name}: {data['total_chunks']} chunks ({state})")

    docs = httpx.get(f"{args.base_url}/api/documents", timeout=30).json()
    print(f"\nKnowledge base now holds {len(docs)} documents, {sum(d['chunk_count'] for d in docs)} chunks.")


if __name__ == "__main__":
    main()
