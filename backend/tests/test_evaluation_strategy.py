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


# ------------------------------------------- three strategies, wins/losses

def test_sign_test_p_value():
    script = _load_script()
    assert script.sign_test_p(0, 0) == 1.0
    assert script.sign_test_p(6, 2) == pytest.approx(0.2891, abs=1e-3)   # the public-benchmark hybrid vs dense split
    assert script.sign_test_p(8, 0) == pytest.approx(0.0078, abs=1e-3)
    assert script.sign_test_p(3, 3) == 1.0


def test_compare_pair_counts_wins_and_losses():
    script = _load_script()
    case = lambda i, hit, mrr, p=0.33: {"id": i, "answerable": True, "hit": hit, "mrr": mrr, "precision_at_k": p, "question": i}
    base = [case("a", False, 0.0), case("b", True, 1.0), case("c", True, 0.5), case("d", True, 1.0),
            {"id": "u1", "answerable": False, "refused": False, "question": "u1"},
            {"id": "u2", "answerable": False, "refused": True, "question": "u2"}]
    new = [case("a", True, 0.5), case("b", False, 0.0), case("c", True, 1.0), case("d", True, 1.0),
           {"id": "u1", "answerable": False, "refused": True, "question": "u1"},
           {"id": "u2", "answerable": False, "refused": False, "question": "u2"}]
    d = script.compare_pair(base, new)
    assert d["hit_gained"] == ["a"] and d["hit_lost"] == ["b"]
    assert d["mrr_better"] == ["a", "c"] and d["mrr_worse"] == ["b"]
    assert [b["id"] for b, _ in d["changed"]] == ["a", "b", "c"]
    assert d["refusal_gained"] == ["u1"] and d["refusal_lost"] == ["u2"]


def _three_way(monkeypatch, rerank_available=True):
    script = _load_script()
    chunks = {
        "dense": [_chunk("noise"), _chunk("BFS uses a queue")],
        "hybrid": [_chunk("BFS uses a queue"), _chunk("noise")],
        "hybrid_rerank": [_chunk("BFS uses a queue"), _chunk("noise")],
    }

    def fake_search(base_url, query, strategy, top_k):
        if query != "What is BFS?":
            return {"results": [], "retrieval_strategy": strategy}, 0.01
        used = strategy if (rerank_available or strategy != "hybrid_rerank") else "hybrid"
        data = {"results": chunks[used], "retrieval_strategy": used}
        if strategy == "hybrid_rerank":
            data["rerank_latency"] = 0.5
            if used != strategy:
                data["retrieval_note"] = "Reranking unavailable (offline); used hybrid retrieval."
        return data, 0.9 if strategy == "hybrid_rerank" else 0.4

    monkeypatch.setattr(script, "search", fake_search)
    return script, script.run_all("http://x", QUESTIONS, ["dense", "hybrid", "hybrid_rerank"], top_k=5, context_k=3)


def test_three_strategy_run_reports_rerank_latency_and_pairwise_results(monkeypatch, capsys):
    script, runs = _three_way(monkeypatch)
    assert list(runs) == ["dense", "hybrid", "hybrid_rerank"]
    rr = runs["hybrid_rerank"][0]
    assert rr["reranked_queries"] == 1 and rr["avg_rerank_ms"] == pytest.approx(500)
    assert runs["dense"][0]["avg_rerank_ms"] is None and rr["fallbacks"] == 0

    args = type("A", (), {"top_k": 5, "context_k": 3})()
    script.print_report(runs, args)
    out = capsys.readouterr().out
    assert "| Metric | Dense | Hybrid | Hybrid+Rerank |" in out
    assert "Avg reranking latency (ms)" in out and "500" in out
    assert "Hybrid vs Dense" in out and "Hybrid+Rerank vs Hybrid" in out and "Hybrid+Rerank vs Dense" in out
    assert "sign-test" in out


def test_rerank_fallback_is_counted_and_never_credited_as_reranked(monkeypatch, capsys):
    script, runs = _three_way(monkeypatch, rerank_available=False)
    rr = runs["hybrid_rerank"][0]
    assert rr["fallbacks"] >= 1
    # The fake backend reports a rerank time even for the failed attempt; it must not count.
    assert rr["reranked_queries"] == 0 and rr["avg_rerank_ms"] is None
    assert any("backend used hybrid" in n and "offline" in n for n in rr["notes"])
    script.print_report(runs, type("A", (), {"top_k": 5, "context_k": 3})())
    assert "WARNING (hybrid_rerank)" in capsys.readouterr().out
