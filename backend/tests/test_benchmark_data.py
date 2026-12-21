"""Integrity checks for the published retrieval benchmark (no backend, no network).

* the question file is well formed and consistent with the document lock file
* the stored summary really is derived from the stored results
* fetch_documents.py accepts only byte-identical documents and never overwrites
* when the documents have been downloaded locally, the evidence passages are present in
  the application's own chunks (an offline version of ``compare_retrieval.py --validate``)
"""
import hashlib
import importlib.util
import json
import os
import re

import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(BACKEND_DIR, "evaluation", "benchmark")
QUESTIONS = os.path.join(BENCH, "questions_public.json")
LOCK = os.path.join(BENCH, "documents.lock.json")
RESULTS = os.path.join(BENCH, "results_public_rerank.json")
SUMMARY = os.path.join(BENCH, "results_summary.json")
DOCS = os.path.join(BENCH, "docs")

QUESTION_TYPES = {"detail", "exact_term", "paraphrase", "definition", "numeric", "unanswerable"}


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(BENCH, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def questions():
    with open(QUESTIONS, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def lock():
    with open(LOCK, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ questions and lock file

def test_question_file_is_well_formed(questions):
    assert len(questions) == 92
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == len(ids)
    assert sum(q["answerable"] for q in questions) == 80
    for q in questions:
        assert q["type"] in QUESTION_TYPES, q["id"]
        assert q["question"].strip(), q["id"]
        if q["answerable"]:
            assert q["evidence"], f"{q['id']}: answerable question without evidence"
            assert q["type"] != "unanswerable", q["id"]
        else:
            assert not q.get("evidence"), f"{q['id']}: unanswerable question with evidence"
            assert q["type"] == "unanswerable", q["id"]
        for item in q.get("evidence", []):
            assert item["document"] and item["text"].strip(), q["id"]


def test_evidence_documents_are_listed_in_the_lock_file(questions, lock):
    locked = {d["file"] for d in lock["documents"]}
    used = {e["document"] for q in questions for e in q.get("evidence", [])}
    assert used <= locked


def test_lock_file_is_pinned(lock):
    assert len(lock["documents"]) == 4
    for d in lock["documents"]:
        assert re.fullmatch(r"[0-9a-f]{64}", d["sha256"]), d["file"]
        assert d["bytes"] > 0 and d["url"].startswith("https://")
    pep = next(d for d in lock["documents"] if d["file"] == "pep-0008.txt")
    assert re.search(r"/python/peps/[0-9a-f]{40}/", pep["url"]), "PEP 8 must be pinned to a commit, not a branch"


# ------------------------------------------------------------------ stored results and summary

def test_stored_summary_matches_stored_results():
    summarize = load_module("summarize_results")
    expected = json.dumps(summarize.build_summary(RESULTS, QUESTIONS), indent=2) + "\n"
    with open(SUMMARY, encoding="utf-8") as f:   # universal newlines: CRLF checkouts compare equal
        stored = f.read()
    assert stored == expected, "results_summary.json is out of date: run summarize_results.py"


def test_summary_records_the_results_file_it_came_from():
    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)
    with open(RESULTS, "rb") as f:
        normalised = f.read().replace(b"\r\n", b"\n")   # same rule as summarize_results.py
    assert summary["source_results_sha256_lf_normalised"] == hashlib.sha256(normalised).hexdigest()


def test_summary_hit_counts_agree_with_hit_rates():
    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)
    for strategy, metrics in summary["metrics"].items():
        assert summary["hits"][strategy] == round(metrics["hit_rate"] * metrics["answerable"])


# ------------------------------------------------------------------ fetch_documents.py

@pytest.fixture
def fetcher():
    return load_module("fetch_documents")


def make_lock(tmp_path, payload=b"hello benchmark"):
    lock_path = tmp_path / "documents.lock.json"
    lock_path.write_text(json.dumps({"documents": [{
        "file": "doc.txt", "url": "https://example.invalid/doc.txt",
        "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}]}), encoding="utf-8")
    return lock_path


def run_fetch(fetcher, monkeypatch, tmp_path, *extra):
    docs = tmp_path / "docs"
    monkeypatch.setattr("sys.argv", ["fetch_documents.py", "--docs", str(docs),
                                     "--lock", str(tmp_path / "documents.lock.json"), *extra])
    return fetcher.main(), docs


def test_check_detects_size_and_hash_problems(fetcher):
    entry = {"sha256": hashlib.sha256(b"abc").hexdigest(), "bytes": 3}
    assert fetcher.check(b"abc", entry) == []
    assert len(fetcher.check(b"abd", entry)) == 1       # same size, different hash
    assert len(fetcher.check(b"abcd", entry)) == 2      # different size and hash


def test_matching_download_is_saved(fetcher, monkeypatch, tmp_path):
    make_lock(tmp_path)
    monkeypatch.setattr(fetcher, "download", lambda url, timeout=60: b"hello benchmark")
    code, docs = run_fetch(fetcher, monkeypatch, tmp_path)
    assert code == 0
    assert (docs / "doc.txt").read_bytes() == b"hello benchmark"


def test_mismatching_download_is_rejected_and_not_written(fetcher, monkeypatch, tmp_path, capsys):
    make_lock(tmp_path)
    monkeypatch.setattr(fetcher, "download", lambda url, timeout=60: b"tampered content")
    code, docs = run_fetch(fetcher, monkeypatch, tmp_path)
    assert code == 1
    assert not (docs / "doc.txt").exists()
    assert "REJECTED" in capsys.readouterr().out


def test_existing_wrong_file_is_reported_and_never_overwritten(fetcher, monkeypatch, tmp_path, capsys):
    make_lock(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "doc.txt").write_bytes(b"my local edit")
    monkeypatch.setattr(fetcher, "download", lambda *a, **k: pytest.fail("must not download over an existing file"))
    code, docs = run_fetch(fetcher, monkeypatch, tmp_path)
    assert code == 1
    assert (docs / "doc.txt").read_bytes() == b"my local edit"
    assert "MISMATCH" in capsys.readouterr().out


def test_verify_mode_never_uses_the_network(fetcher, monkeypatch, tmp_path, capsys):
    make_lock(tmp_path)
    monkeypatch.setattr(fetcher, "download", lambda *a, **k: pytest.fail("--verify must not download"))
    code, _ = run_fetch(fetcher, monkeypatch, tmp_path, "--verify")
    assert code == 1
    assert "MISSING" in capsys.readouterr().out


# ------------------------------------------------------------------ local documents (skipped in CI)

def local_documents_present(lock):
    return all(os.path.exists(os.path.join(DOCS, d["file"])) for d in lock["documents"])


def test_local_documents_match_the_lock_file(lock):
    if not local_documents_present(lock):
        pytest.skip("benchmark documents not downloaded (run evaluation/benchmark/fetch_documents.py)")
    for d in lock["documents"]:
        with open(os.path.join(DOCS, d["file"]), "rb") as f:
            data = f.read()
        assert len(data) == d["bytes"], d["file"]
        assert hashlib.sha256(data).hexdigest() == d["sha256"], d["file"]


def test_every_evidence_passage_is_inside_one_chunk(questions, lock):
    """Offline equivalent of ``compare_retrieval.py --validate`` using the application's chunker."""
    if not local_documents_present(lock):
        pytest.skip("benchmark documents not downloaded (run evaluation/benchmark/fetch_documents.py)")
    from app.services.chunking import chunk_text
    from app.services.evaluation import normalize_text

    chunks = {}
    for d in lock["documents"]:
        with open(os.path.join(DOCS, d["file"]), encoding="utf-8") as f:
            pieces = [normalize_text(c) for c, _, _ in chunk_text(f.read(), 1000, 150)]
        assert len(pieces) == d["chunks_at_1000_150"], d["file"]
        chunks[d["file"]] = pieces

    problems = [
        f"{q['id']}: {e['text']!r}"
        for q in questions for e in q.get("evidence", [])
        if not any(normalize_text(e["text"]) in c for c in chunks[e["document"]])
    ]
    assert not problems, "evidence not found in any chunk:\n" + "\n".join(problems)
