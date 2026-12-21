"""Stage 3: strategy-aware evaluation and the retrieval-only comparison script."""
import importlib.util
import os

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import RAGResponse, RetrievalResult

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_ollama_warmup(monkeypatch):
    """run_evaluation warms up the generation model first; never call Ollama in tests."""
    async def fake_generate(prompt):
        return "pong"

    monkeypatch.setattr("app.services.evaluation.generate_text", fake_generate)


def _mock_ask(seen):
    async def mock_ask_question(req):
        seen.append(req.strategy)
        return RAGResponse(
            answer="I'm sorry, not available.",
            sources=[RetrievalResult(text="The adjacency matrix is defined.", score=0.03,
                                     metadata={"filename": "t.pdf"})],
            retrieval_strategy=req.strategy or "dense",
            retrieval_latency=0.25,
        )
    return mock_ask_question


@pytest.mark.parametrize("strategy", ["dense", "hybrid"])
def test_evaluation_passes_strategy_and_reports_latencies(monkeypatch, strategy):
    seen = []
    monkeypatch.setattr("app.services.evaluation.ask_question", _mock_ask(seen))
    response = client.post(f"/api/evaluation/run?strategy={strategy}")
    assert response.status_code == 200
    data = response.json()

    assert seen == [strategy] * 10
    assert data["summary"]["retrieval_strategy"] == strategy
    assert data["summary"]["average_retrieval_latency"] == pytest.approx(0.25)
    assert data["summary"]["average_latency"] >= 0          # end-to-end still reported
    assert all(r["retrieval_strategy"] == strategy for r in data["results"])
    assert all(r["retrieval_latency"] == pytest.approx(0.25) for r in data["results"])


def test_evaluation_default_strategy_is_dense(monkeypatch):
    seen = []
    monkeypatch.setattr("app.services.evaluation.ask_question", _mock_ask(seen))
    data = client.post("/api/evaluation/run").json()
    assert seen == [None] * 10                              # request leaves it to the config
    assert data["summary"]["retrieval_strategy"] == "dense"


def test_evaluation_rejects_unknown_strategy():
    assert client.post("/api/evaluation/run?strategy=sparse").status_code == 422


def test_evaluation_without_retrieval_latency_reports_none(monkeypatch):
    async def legacy_ask(req):
        return RAGResponse(answer="not available", sources=[])

    monkeypatch.setattr("app.services.evaluation.ask_question", legacy_ask)
    data = client.post("/api/evaluation/run").json()
    assert data["summary"]["average_retrieval_latency"] is None


# ----------------------------------------------------- compare_retrieval.py

def _load_script():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation", "compare_retrieval.py")
    spec = importlib.util.spec_from_file_location("compare_retrieval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QUESTIONS = [
    {"id": "q1", "question": "What is BFS?", "expected_terms": ["BFS"], "answerable": True},
    {"id": "q2", "question": "What is DFS?", "expected_terms": ["DFS"], "answerable": True},
    {"id": "q3", "question": "Capital of France?", "expected_terms": [], "answerable": False},
]


def _chunk(text):
    return {"text": text, "score": 0.5, "metadata": {"page": 1, "chunk_index": 0, "filename": "f.pdf"}}


def test_compare_script_scores_with_context_cut(monkeypatch):
    script = _load_script()
    responses = {
        "What is BFS?": [_chunk("noise"), _chunk("BFS uses a queue"), _chunk("BFS again"), _chunk("BFS 4th")],
        "What is DFS?": [_chunk("nothing relevant")],
        "Capital of France?": [],
    }

    def fake_search(base_url, query, strategy, top_k):
        return {"results": responses[query], "retrieval_strategy": strategy}, 0.01

    monkeypatch.setattr(script, "search", fake_search)
    summary, cases = script.run_all("http://x", QUESTIONS, ["hybrid"], top_k=5, context_k=3)["hybrid"]

    q1, q2, q3 = cases
    assert q1["returned"] == 3                     # 4th chunk is beyond the context cut
    assert q1["hit"] and q1["mrr"] == 0.5 and q1["precision_at_k"] == pytest.approx(2 / 3)
    assert not q2["hit"] and q2["mrr"] == 0.0
    assert q3["refused"] is True
    assert summary["hit_rate"] == 0.5
    assert summary["mrr"] == pytest.approx(0.25)
    assert summary["unanswerable_no_context"] == 1
    assert summary["notes"] == []


def test_compare_script_flags_backend_fallback(monkeypatch):
    script = _load_script()

    def fake_search(base_url, query, strategy, top_k):
        return {"results": [], "retrieval_strategy": "dense", "retrieval_note": "BM25 down"}, 0.01

    monkeypatch.setattr(script, "search", fake_search)
    summary, _ = script.run_all("http://x", QUESTIONS, ["hybrid"], top_k=5, context_k=3)["hybrid"]
    assert summary["notes"] and "BM25 down" in summary["notes"][0]


def test_compare_script_interleaves_strategies_per_question(monkeypatch):
    script = _load_script()
    calls = []

    def fake_search(base_url, query, strategy, top_k):
        calls.append((query, strategy))
        return {"results": [], "retrieval_strategy": strategy}, 0.01

    monkeypatch.setattr(script, "search", fake_search)
    runs = script.run_all("http://x", QUESTIONS, ["dense", "hybrid"], top_k=5, context_k=3)

    timed = calls[2:]  # the first two calls are the warm-ups
    assert timed == [
        ("What is BFS?", "dense"), ("What is BFS?", "hybrid"),     # dense first
        ("What is DFS?", "hybrid"), ("What is DFS?", "dense"),     # order swapped
        ("Capital of France?", "dense"), ("Capital of France?", "hybrid"),
    ]
    assert set(runs) == {"dense", "hybrid"} and len(runs["dense"][1]) == 3


# ------------------------------------------- evidence-based benchmark format

def test_evidence_matching_ignores_case_whitespace_and_checks_document():
    script = _load_script()
    ev = [{"document": "a.pdf", "text": "Dropout (rate = 0.5)"}]
    assert script.evidence_matches(ev, "a.pdf", "with\nDropout   (rate = 0.5).")
    assert script.evidence_matches(ev, "a.pdf", "DROPOUT (RATE = 0.5)")
    assert not script.evidence_matches(ev, "b.pdf", "Dropout (rate = 0.5)")   # wrong document
    assert not script.evidence_matches(ev, "a.pdf", "Dropout (rate = 0.3)")
    assert script.evidence_matches([{"text": "x"}], "any.pdf", "x")           # no document = any


def test_evidence_questions_scored_by_evidence_not_expected_terms():
    script = _load_script()
    q = {"id": "e1", "question": "q", "answerable": True,
         "evidence": [{"document": "a.pdf", "text": "57.89%"}]}
    good = {"text": "accuracy of 57.89%", "metadata": {"filename": "a.pdf"}}
    other = {"text": "accuracy of 57.89%", "metadata": {"filename": "b.pdf"}}
    noise = {"text": "unrelated", "metadata": {"filename": "a.pdf"}}
    scored = script.score_case(q, [noise, other, good])
    assert scored["hit"] and scored["mrr"] == pytest.approx(1 / 3)
    assert scored["precision_at_k"] == pytest.approx(1 / 3)


def test_validate_evidence_reports_missing_passages(monkeypatch):
    script = _load_script()

    def fake_http_json(url, body=None, timeout=120):
        if url.endswith("/api/documents"):
            return [{"document_id": "d1", "filename": "a.pdf"}]
        return [{"text": "The  model reached 57.89%\naccuracy"}]

    monkeypatch.setattr(script, "http_json", fake_http_json)
    questions = [
        {"id": "ok", "answerable": True, "evidence": [{"document": "a.pdf", "text": "reached 57.89% accuracy"}]},
        {"id": "gone", "answerable": True, "evidence": [{"document": "a.pdf", "text": "not in the document"}]},
        {"id": "nodoc", "answerable": True, "evidence": [{"document": "missing.pdf", "text": "x"}]},
        {"id": "noev", "answerable": True, "evidence": []},
        {"id": "refuse", "answerable": False, "evidence": []},
    ]
    problems = script.validate_evidence("http://x", questions)
    assert len(problems) == 3
    assert any("gone" in p for p in problems)
    assert any("missing.pdf" in p for p in problems)
    assert any("noev" in p and "no evidence" in p for p in problems)
