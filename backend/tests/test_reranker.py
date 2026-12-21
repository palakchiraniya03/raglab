"""The cross-encoder reranker service and the hybrid_rerank retrieval strategy.

The real model is never loaded here: ``reranker._load_model`` is replaced with a
fake whose scores are easy to reason about.
"""
import sys
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services import reranker, retrieval
from app.services.reranker import RerankerError

from tests.test_hybrid_retrieval import CORPUS, bm25_from_corpus, dense_scores, run  # noqa: F401  (fixture reuse)

client = TestClient(app)

# qdrant-client imports the fastembed *package* whenever it is installed, so "fastembed in
# sys.modules" says nothing about us. The module that defines the cross-encoder is only
# imported by reranker._load_model, which is what must stay lazy.
MODEL_MODULE = "fastembed.rerank.cross_encoder"

SCORES = {"p-adj": 0.56, "p-bfs": 0.55, "p-fied": 0.54, "p-dfs": 0.53, "p-math": 0.52}
QUERY = "matrix Laplacian BFS DFS Fiedler"


class FakeModel:
    """Scores a passage by how many of ``favour`` words it contains (deterministic)."""

    def __init__(self, favour=("Stack",)):
        self.favour = favour
        self.calls = []

    def rerank(self, query, passages):
        self.calls.append((query, list(passages)))
        return [float(sum(w in p for w in self.favour)) for p in passages]


def install(monkeypatch, model=None):
    model = model or FakeModel()
    loads = []

    def loader(name, cache_dir):
        loads.append((name, cache_dir))
        return model

    monkeypatch.setattr(reranker, "_load_model", loader)
    return model, loads


# ------------------------------------------------------------------ service

def test_importing_modules_does_not_import_the_cross_encoder_or_load_a_model():
    assert MODEL_MODULE not in sys.modules
    assert reranker.status()["loaded"] is False


def test_model_is_loaded_lazily_and_only_once(monkeypatch):
    model, loads = install(monkeypatch)
    assert loads == []
    assert reranker.rerank("q", ["a Stack", "b"]) == [1.0, 0.0]
    reranker.rerank("q2", ["c"])
    assert len(loads) == 1
    assert loads[0] == (settings.RERANK_MODEL, settings.RERANK_CACHE_DIR)
    status = reranker.status()
    assert status["loaded"] is True and status["loaded_model"] == settings.RERANK_MODEL
    assert status["load_seconds"] is not None and status["last_error"] is None


def test_empty_passages_return_empty_without_loading(monkeypatch):
    _, loads = install(monkeypatch)
    assert reranker.rerank("q", []) == []
    assert loads == [] and reranker.status()["loaded"] is False


def test_load_failure_raises_rerankererror_and_is_remembered(monkeypatch):
    attempts = []

    def failing(name, cache_dir):
        attempts.append(1)
        raise OSError("offline")

    monkeypatch.setattr(reranker, "_load_model", failing)
    for _ in range(3):
        with pytest.raises(RerankerError, match="could not be loaded"):
            reranker.rerank("q", ["passage"])
    assert len(attempts) == 1  # the failure is cached, not retried per request
    assert "offline" in reranker.status()["last_error"]
    assert reranker.status()["loaded"] is False


def test_failed_load_is_retried_after_the_cooldown(monkeypatch):
    attempts = []
    model = FakeModel()

    def flaky(name, cache_dir):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("offline")
        return model

    monkeypatch.setattr(reranker, "_load_model", flaky)
    monkeypatch.setattr(settings, "RERANK_RETRY_SECONDS", 0.0)
    with pytest.raises(RerankerError):
        reranker.rerank("q", ["x"])
    assert reranker.rerank("q", ["a Stack"]) == [1.0]
    assert len(attempts) == 2 and reranker.status()["last_error"] is None


def test_missing_fastembed_gives_an_actionable_message(monkeypatch):
    def no_package(name, cache_dir):
        raise ModuleNotFoundError("No module named 'fastembed'", name="fastembed")

    monkeypatch.setattr(reranker, "_load_model", no_package)
    with pytest.raises(RerankerError, match="requirements-rerank.txt") as exc:
        reranker.rerank("q", ["x"])
    assert "not installed" in str(exc.value)
    assert "requirements-rerank.txt" in reranker.status()["last_error"]


def test_other_import_errors_are_not_mislabelled_as_a_missing_package():
    broken_dependency = ImportError("DLL load failed", name="onnxruntime")
    assert "requirements-rerank.txt" not in reranker._describe_load_error(broken_dependency)
    assert "ImportError" in reranker._describe_load_error(broken_dependency)
    assert "requirements-rerank.txt" in reranker._describe_load_error(
        ModuleNotFoundError("x", name="fastembed.rerank.cross_encoder"))


def test_inference_failure_and_wrong_score_count_raise_rerankererror(monkeypatch):
    class Broken:
        def rerank(self, query, passages):
            raise RuntimeError("onnx exploded")

    install(monkeypatch, Broken())
    with pytest.raises(RerankerError, match="Reranking failed"):
        reranker.rerank("q", ["x"])

    class Short:
        def rerank(self, query, passages):
            return [0.1]

    reranker.reset()
    install(monkeypatch, Short())
    with pytest.raises(RerankerError, match="1 scores for 2 passages"):
        reranker.rerank("q", ["x", "y"])


# --------------------------------------------------------- retrieval strategy

@pytest.mark.asyncio
async def test_hybrid_rerank_reorders_candidates_and_reports_diagnostics(monkeypatch):
    model, _ = install(monkeypatch, FakeModel(favour=("Stack",)))
    hybrid = await run(QUERY, SCORES, strategy="hybrid", top_k=5)
    reranked = await run(QUERY, SCORES, strategy="hybrid_rerank", top_k=3)

    assert reranked.strategy == "hybrid_rerank" and reranked.note is None
    assert reranked.rerank_latency is not None and reranked.rerank_latency >= 0
    assert len(reranked) == 3
    # "p-dfs" is the only chunk mentioning "Stack": the reranker moves it to the top.
    assert reranked[0]["chunk_id"] == "p-dfs"
    assert reranked[0]["rerank_rank"] == 1 and reranked[0]["rerank_score"] == 1.0
    assert reranked[0]["hybrid_rank"] == [r["chunk_id"] for r in hybrid].index("p-dfs") + 1
    assert reranked[0]["score"] == reranked[0]["rerank_score"]
    # Hybrid diagnostics survive; ranks are consecutive and the rest keep hybrid order (ties).
    assert reranked[0]["rrf_score"] is not None and reranked[0]["bm25_rank"] is not None
    assert [r["rerank_rank"] for r in reranked] == [1, 2, 3]
    rest = [r["chunk_id"] for r in reranked[1:]]
    assert rest == [r["chunk_id"] for r in hybrid if r["chunk_id"] != "p-dfs"][:2]
    # It reranks the hybrid candidate set, never anything else.
    assert {r["chunk_id"] for r in reranked} <= {r["chunk_id"] for r in
                                                 await run(QUERY, SCORES, strategy="hybrid", top_k=10)}
    assert len(model.calls) >= 1 and model.calls[0][0] == QUERY


@pytest.mark.asyncio
async def test_candidate_count_is_fixed_regardless_of_top_k(monkeypatch):
    model, _ = install(monkeypatch)
    await run(QUERY, SCORES, strategy="hybrid_rerank", top_k=2)
    assert len(model.calls[0][1]) == min(settings.RERANK_CANDIDATES, len(CORPUS))

    monkeypatch.setattr(settings, "RERANK_CANDIDATES", 3)
    model.calls.clear()
    results = await run(QUERY, SCORES, strategy="hybrid_rerank", top_k=2)
    assert len(model.calls[0][1]) == 3 and len(results) == 2


@pytest.mark.asyncio
async def test_empty_candidates_return_empty_without_loading_the_model(monkeypatch):
    _, loads = install(monkeypatch)
    results = await run("What is the?", {}, strategy="hybrid_rerank")  # only stop words: no candidates
    assert list(results) == []
    assert results.strategy == "hybrid_rerank" and results.note is None
    assert loads == [] and reranker.status()["loaded"] is False


@pytest.mark.asyncio
async def test_model_load_failure_falls_back_to_hybrid_transparently(monkeypatch):
    def failing(name, cache_dir):
        raise OSError("no network and no cache")

    monkeypatch.setattr(reranker, "_load_model", failing)
    hybrid = await run(QUERY, SCORES, strategy="hybrid", top_k=3)
    fallback = await run(QUERY, SCORES, strategy="hybrid_rerank", top_k=3)

    assert fallback.strategy == "hybrid"                      # never reported as reranked
    assert "Reranking unavailable" in fallback.note and "no network and no cache" in fallback.note
    assert list(fallback) == list(hybrid)                     # identical to plain hybrid
    assert all("rerank_score" not in r for r in fallback)


@pytest.mark.asyncio
async def test_inference_failure_also_falls_back_to_hybrid(monkeypatch):
    class Broken:
        def rerank(self, query, passages):
            raise RuntimeError("onnx exploded")

    install(monkeypatch, Broken())
    fallback = await run(QUERY, SCORES, strategy="hybrid_rerank", top_k=3)
    assert fallback.strategy == "hybrid" and "onnx exploded" in fallback.note
    assert all(r.get("rerank_rank") is None for r in fallback)


@pytest.mark.asyncio
async def test_unexpected_reranker_exceptions_never_break_answering(monkeypatch):
    monkeypatch.setattr(reranker, "rerank", lambda q, p: (_ for _ in ()).throw(ValueError("boom")))
    results = await run(QUERY, SCORES, strategy="hybrid_rerank", top_k=3)
    assert results.strategy == "hybrid" and "boom" in results.note and len(results) == 3


@pytest.mark.asyncio
async def test_bm25_unavailable_means_dense_result_and_no_reranking(monkeypatch):
    from app.services import bm25_store

    def broken(*a, **k):
        raise bm25_store.BM25StoreError("index unavailable")

    monkeypatch.setattr(bm25_store, "search", broken)
    _, loads = install(monkeypatch)
    results = await run("What is BFS?", {"p-bfs": 0.62, "p-adj": 0.55}, strategy="hybrid_rerank")
    assert results.strategy == "dense"
    assert "unavailable" in results.note and "Reranking was not applied" in results.note
    assert loads == []


# ------------------------------------------------------- strategy selection

@pytest.mark.asyncio
async def test_dense_and_hybrid_never_touch_the_reranker(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("reranker used by a non-rerank strategy")

    monkeypatch.setattr(reranker, "rerank", forbidden)
    monkeypatch.setattr(reranker, "_get_model", forbidden)
    for strategy in ("dense", "hybrid"):
        results = await run(QUERY, SCORES, strategy=strategy, top_k=3)
        assert results.strategy == strategy and results.rerank_latency is None
    assert reranker.status()["loaded"] is False
    assert MODEL_MODULE not in sys.modules


def test_strategy_selection_and_default(monkeypatch):
    assert retrieval.STRATEGIES == ("dense", "hybrid", "hybrid_rerank")
    assert settings.RETRIEVAL_STRATEGY == "dense"            # dense stays the default
    assert retrieval.resolve_strategy(None) == "dense"
    assert retrieval.resolve_strategy("HYBRID_RERANK") == "hybrid_rerank"
    with pytest.raises(retrieval.RetrievalError, match="Unknown retrieval strategy"):
        retrieval.resolve_strategy("rerank")


def test_api_accepts_hybrid_rerank_and_returns_diagnostics(monkeypatch):
    install(monkeypatch, FakeModel(favour=("Stack",)))
    embed, search = dense_scores(SCORES)
    with embed, search:
        response = client.post("/api/retrieval/search", json={"query": QUERY, "top_k": 3, "strategy": "hybrid_rerank"})
    assert response.status_code == 200
    data = response.json()
    assert data["retrieval_strategy"] == "hybrid_rerank" and data["retrieval_note"] is None
    assert data["rerank_latency"] is not None
    first = data["results"][0]
    assert first["rerank_rank"] == 1 and first["rerank_score"] == 1.0 and first["hybrid_rank"] >= 1


def test_missing_package_falls_back_to_hybrid_with_a_clear_note(monkeypatch):
    def no_package(name, cache_dir):
        raise ModuleNotFoundError("No module named 'fastembed'", name="fastembed")

    monkeypatch.setattr(reranker, "_load_model", no_package)
    embed, search = dense_scores(SCORES)
    with embed, search:
        data = client.post("/api/retrieval/search", json={"query": QUERY, "top_k": 3, "strategy": "hybrid_rerank"}).json()
    assert data["retrieval_strategy"] == "hybrid"
    assert "pip install -r requirements-rerank.txt" in data["retrieval_note"]
    assert data["results"] and all(r["rerank_score"] is None for r in data["results"])


def test_api_reports_the_strategy_actually_used_on_fallback(monkeypatch):
    monkeypatch.setattr(reranker, "_load_model", lambda n, c: (_ for _ in ()).throw(OSError("offline")))
    embed, search = dense_scores(SCORES)
    with embed, search:
        response = client.post("/api/retrieval/search", json={"query": QUERY, "top_k": 3, "strategy": "hybrid_rerank"})
    data = response.json()
    assert response.status_code == 200
    assert data["retrieval_strategy"] == "hybrid" and "offline" in data["retrieval_note"]
    assert data["results"] and data["results"][0]["rerank_score"] is None


def test_api_rejects_unknown_strategy_and_status_endpoint_does_not_load(monkeypatch):
    assert client.post("/api/retrieval/search", json={"query": "x", "strategy": "rerank"}).status_code == 422
    status = client.get("/api/retrieval/rerank/status").json()
    assert status["loaded"] is False and status["model"] == settings.RERANK_MODEL
    assert MODEL_MODULE not in sys.modules


def test_rag_endpoint_carries_strategy_and_rerank_latency(monkeypatch):
    install(monkeypatch, FakeModel(favour=("Stack",)))
    embed, search = dense_scores(SCORES)
    with embed, search, patch("app.api.rag.generate_text", new=AsyncMock(return_value="An answer [Source 1].")):
        response = client.post("/api/rag/ask", json={"query": QUERY, "top_k": 5, "strategy": "hybrid_rerank"})
    data = response.json()
    assert response.status_code == 200
    assert data["retrieval_strategy"] == "hybrid_rerank" and data["rerank_latency"] is not None
    assert data["sources"][0]["rerank_rank"] == 1 and len(data["sources"]) <= settings.RAG_MAX_CONTEXT_CHUNKS
