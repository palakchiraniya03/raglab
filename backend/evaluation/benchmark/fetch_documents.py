"""Download the benchmark source documents and verify them against documents.lock.json.

The documents are third-party texts and are not stored in this repository. Each one is
fetched from its original URL and accepted only if its size and SHA-256 match the lock
file, so everyone benchmarks byte-identical text.

Usage (from the backend/ folder, standard library only):
    python evaluation/benchmark/fetch_documents.py            # download missing files, verify all
    python evaluation/benchmark/fetch_documents.py --verify   # only verify files already in docs/ (no network)

Existing files are never overwritten: a file that is present but does not match is
reported and left in place so that you can inspect it.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK_PATH = os.path.join(HERE, "documents.lock.json")


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(data: bytes, entry: dict) -> list:
    """Return a list of problems (empty when the bytes match the lock entry)."""
    problems = []
    if len(data) != entry["bytes"]:
        problems.append(f"size {len(data)} != expected {entry['bytes']}")
    if sha256_of(data) != entry["sha256"]:
        problems.append(f"sha256 {sha256_of(data)} != expected {entry['sha256']}")
    return problems


def download(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "raglab-benchmark-fetch"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", default=os.path.join(HERE, "docs"), help="folder for the documents")
    parser.add_argument("--lock", default=LOCK_PATH, help="path of documents.lock.json")
    parser.add_argument("--verify", action="store_true", help="verify existing files only; never touch the network")
    args = parser.parse_args()

    with open(args.lock, encoding="utf-8") as f:
        entries = json.load(f)["documents"]
    os.makedirs(args.docs, exist_ok=True)

    failures = 0
    for entry in entries:
        path = os.path.join(args.docs, entry["file"])
        if os.path.exists(path):
            with open(path, "rb") as f:
                problems = check(f.read(), entry)
            if problems:
                failures += 1
                print(f"MISMATCH {entry['file']}: " + "; ".join(problems))
            else:
                print(f"ok       {entry['file']} (verified)")
            continue
        if args.verify:
            failures += 1
            print(f"MISSING  {entry['file']}")
            continue
        try:
            data = download(entry["url"])
        except (urllib.error.URLError, OSError) as e:
            failures += 1
            print(f"FAILED   {entry['file']}: could not download {entry['url']}: {e}")
            continue
        problems = check(data, entry)
        if problems:
            failures += 1
            print(f"REJECTED {entry['file']}: downloaded content does not match the lock file: " + "; ".join(problems))
            continue
        with open(path, "wb") as f:
            f.write(data)
        print(f"fetched  {entry['file']} ({len(data)} bytes, sha256 verified)")

    if failures:
        print(f"\n{failures} problem(s). Nothing was overwritten.")
        return 1
    print("\nAll benchmark documents are present and match the lock file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
