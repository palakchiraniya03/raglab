"""Stage 2b: hybrid retrieval (dense + BM25 + RRF) through search_chunks and the APIs."""
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.models import ScoredPoint

from app.config import settings
from app.main import app
from app.services import bm25_store, retrieval
from app.services.retrieval import RetrievalError, meaningful_query_terms, search_chunks

client = TestClient(app)


def _payload(doc, idx, text, filename=None):
    return {"text": text, "document_id": doc, "filename": filename or f"{doc}.pdf",
            "file_type": "pdf", "page": idx + 1, "chunk_index": idx,
            "char_start": 0, "char_end": len(text)}


# Corpus shared by the fake Qdrant (dense) and the BM25 index (rebuilt from the
# same points, exactly as in production).
CORPUS = {
    "p-adj": _payload("docA", 0, "The adjacency matrix A has A_i,j = 1 if an edge exists and 0 otherwise."),
    "p-bfs": _payload("docA", 1, "BFS explores layer-by-layer using a Queue; it runs in O(V+E) time."),
    "p-fied": _payload("docB", 0, "The Fiedler value is the second smallest eigenvalue of the Laplacian L."),
    "p-dfs": _payload("docB", 1, "DFS goes deep along each branch before backtracking, using a Stack."),
    "p-math": _payload("docB", 2, "Unnormalized Laplacian: 𝐿 = 𝐷 − 𝐴 where 𝐷 is the degree matrix."),
}


@pytest.fixture(autouse=True)
def bm25_from_corpus(monkeypatch):
    bm25_store.configure_persistence(enabled=False)
    monkeypatch.setattr(
        bm25_store, "scroll_all_points",
        lambda with_payload=True: [(pid, dict(p) if with_payload else {}) for pid, p in sorted(CORPUS.items())],
    )
    yield
    bm25_store.configure_persistence(enabled=False)


def dense_scores(scores):
    """Patch embedding + Qdrant search to return the given {point_id: cosine} scores."""
    def fake_search_vectors(query_vector, top_k, document_id=None):
        hits = [
            ScoredPoint(id=pid, version=1, score=s, payload=dict(CORPUS[pid]))
            for pid, s in sorted(scores.items(), key=lambda kv: -kv[1])
            if document_id is None or CORPUS[pid]["document_id"] == document_id
        ]
        return hits[:top_k]

    return (
        patch("app.services.retrieval.embed_text", new=AsyncMock(return_value=[0.1, 0.2])),
        patch("app.services.retrieval.search_vectors", side_effect=fake_search_vectors),
    )


async def run(query, scores, **kwargs):
    embed_patch, search_patch = dense_scores(scores)
    with embed_patch, search_patch:
        return await search_chunks(query, **kwargs)


# ---------------------------------------------------------------- dense path

@pytest.mark.asyncio
async def test_default_strategy_is_dense_and_unchanged(monkeypatch):
    called = []
    monkeypatch.setattr(bm25_store, "search", lambda *a, **k: called.append(1) or [])
    results = await run("What is BFS?", {"p-bfs": 0.62, "p-adj": 0.48})

    assert results.strategy == "dense" and results.note is None
    assert called == []                                # BM25 never touched
    assert len(results) == 1                           # 0.48 + boost(0) < 0.50 threshold
    r = results[0]
    assert set(r) == {"text", "score", "semantic_score", "lexical_boost",
                      "final_score", "selected", "metadata"}
    assert r["semantic_score"] == 0.62
    assert r["lexical_boost"] == pytest.approx(0.07)  # "bfs" is the only meaningful token
    assert r["score"] == r["final_score"] == pytest.approx(0.69)
    assert r["metadata"] == {k: v for k, v in CORPUS["p-bfs"].items() if k != "text"}


@pytest.mark.asyncio
async def test_explicit_dense_matches_default():
    scores = {"p-bfs": 0.62, "p-adj": 0.55}
    assert list(await run("What is BFS?", scores)) == list(await run("What is BFS?", scores, strategy="dense"))


@pytest.mark.asyncio
async def test_configured_default_strategy_is_used(monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_STRATEGY", "hybrid")
    results = await run("What is BFS?", {"p-bfs": 0.62})
    assert results.strategy == "hybrid"


@pytest.mark.asyncio
async def test_unknown_strategy_rejected():
    with pytest.raises(RetrievalError, match="Unknown retrieval strategy"):
        await run("What is BFS?", {}, strategy="sparse")


# --------------------------------------------------------------- hybrid path

@pytest.mark.asyncio
async def test_hybrid_surfaces_exact_keyword_chunk_dense_misses():
    # Dense ranks an irrelevant chunk above threshold and the O(V+E) chunk below it.
    results = await run("What is the complexity O(V+E)?", {"p-adj": 0.56, "p-bfs": 0.41},
                        strategy="hybrid")
    ids = [r["chunk_id"] for r in results]
    assert "p-bfs" in ids
    bfs = next(r for r in results if r["chunk_id"] == "p-bfs")
    assert bfs["dense_rank"] is None and bfs["bm25_rank"] == 1
    assert bfs["semantic_score"] is None and bfs["bm25_score"] > 0


@pytest.mark.asyncio
async def test_chunk_in_both_lists_is_fused_once_and_ranked_first():
    results = await run("What is BFS?", {"p-bfs": 0.70, "p-adj": 0.55}, strategy="hybrid")
    ids = [r["chunk_id"] for r in results]
    assert ids[0] == "p-bfs"
    assert len(ids) == len(set(ids))                   # deduplicated
    top = results[0]
    assert top["dense_rank"] == 1 and top["bm25_rank"] == 1
    assert top["rrf_score"] == pytest.approx(2 / (settings.RRF_K + 1))
    assert top["score"] == top["final_score"] == top["rrf_score"]
    assert top["semantic_score"] == 0.70               # dense diagnostics preserved
    assert top["selected"] is True


@pytest.mark.asyncio
async def test_hybrid_preserves_text_and_metadata_for_citations():
    results = await run("What is the Fiedler value?", {"p-fied": 0.66}, strategy="hybrid")
    top = results[0]
    assert top["chunk_id"] == "p-fied"
    assert top["text"] == CORPUS["p-fied"]["text"]
    assert top["metadata"] == {k: v for k, v in CORPUS["p-fied"].items() if k != "text"}


@pytest.mark.asyncio
async def test_hybrid_unanswerable_question_still_returns_nothing():
    # Dense finds nothing above threshold; "capital"/"france" appear in no chunk.
    results = await run("What is the capital of France?", {"p-adj": 0.42, "p-dfs": 0.40},
                        strategy="hybrid")
    assert list(results) == []
    assert results.strategy == "hybrid"


@pytest.mark.asyncio
async def test_mixed_case_typo_does_not_match_single_letter_symbols(monkeypatch):
    # Regression for "what is the capital of fRance?": a formula chunk containing
    # the symbol F must not be returned via a camelCase fragment "f".
    pda = dict(CORPUS)
    pda["p-pda"] = _payload("docC", 0, "The PDA is represented as M = (Q, S, G, d, q0, Z0, F).")
    monkeypatch.setattr(
        bm25_store, "scroll_all_points",
        lambda with_payload=True: [(pid, dict(p) if with_payload else {}) for pid, p in sorted(pda.items())],
    )
    bm25_store.reset()
    results = await run("what is the capital of fRance?", {}, strategy="hybrid")
    assert list(results) == []


def _use_corpus(monkeypatch, extra):
    """Add chunks for one test (restored afterwards), visible to both fake Qdrant and BM25."""
    for pid, payload in extra.items():
        monkeypatch.setitem(CORPUS, pid, payload)
    bm25_store.reset()


@pytest.mark.asyncio
async def test_bm25_only_chunk_needs_enough_query_word_coverage(monkeypatch):
    _use_corpus(monkeypatch, {
        "p-code": _payload("docC", 0, "edges = list(nx.bfs_edges(G, source)) # bfs tree"),
        "p-def": _payload("docC", 1, "Breadth-First Search (BFS) visits nodes level by level."),
    })
    # 3 meaningful words: breadth-first, search, bfs. The code chunk covers only
    # "bfs" (1/3) and is dropped; the definition covers all three and is kept.
    results = await run("What is Breadth-First Search (BFS)?", {}, strategy="hybrid")
    ids = [r["chunk_id"] for r in results]
    assert "p-def" in ids
    assert "p-code" not in ids


@pytest.mark.asyncio
async def test_coverage_rule_does_not_apply_to_chunks_dense_also_found(monkeypatch):
    _use_corpus(monkeypatch, {
        "p-code": _payload("docC", 0, "edges = list(nx.bfs_edges(G, source)) # bfs tree"),
    })
    results = await run("What is Breadth-First Search (BFS)?", {"p-code": 0.6}, strategy="hybrid")
    code = next(r for r in results if r["chunk_id"] == "p-code")
    assert code["dense_rank"] == 1 and code["bm25_rank"] is not None


@pytest.mark.asyncio
async def test_coverage_threshold_is_configurable(monkeypatch):
    _use_corpus(monkeypatch, {
        "p-code": _payload("docC", 0, "edges = list(nx.bfs_edges(G, source)) # bfs tree"),
    })
    monkeypatch.setattr(settings, "HYBRID_MIN_TERM_COVERAGE", 0.0)
    results = await run("What is Breadth-First Search (BFS)?", {}, strategy="hybrid")
    assert "p-code" in [r["chunk_id"] for r in results]


def test_query_term_groups_and_coverage():
    from app.services.retrieval import query_term_groups, term_coverage
    groups = query_term_groups("What is Breadth-First Search (BFS)?")
    assert groups == [frozenset({"breadth-first", "breadth", "first"}), frozenset({"search"}), frozenset({"bfs"})]
    assert query_term_groups("What is the?") == []
    assert query_term_groups("BFS bfs BFS") == [frozenset({"bfs"})]
    assert term_coverage(groups, ["bfs"]) == pytest.approx(1 / 3)
    assert term_coverage(groups, ["breadth", "search", "bfs"]) == 1.0
    assert term_coverage([], ["anything"]) == 0.0


def test_meets_term_coverage_needs_two_words_for_multiword_questions():
    from app.services.retrieval import meets_term_coverage
    one = [frozenset({"bfs"})]
    two = [frozenset({"capital"}), frozenset({"australia"})]
    three = [frozenset({"breadth-first", "breadth", "first"}), frozenset({"search"}), frozenset({"bfs"})]
    assert meets_term_coverage(one, ["bfs"], 0.5)            # single-word question: one match is enough
    assert not meets_term_coverage(one, ["other"], 0.5)
    assert not meets_term_coverage(two, ["capital"], 0.5)    # 1 of 2 used to pass at 50%
    assert meets_term_coverage(two, ["capital", "australia"], 0.5)
    assert not meets_term_coverage(three, ["bfs"], 0.5)
    assert meets_term_coverage(three, ["search", "bfs"], 0.5)
    assert not meets_term_coverage([], ["anything"], 0.5)
    assert meets_term_coverage(two, ["capital"], 0.0)        # 0 disables the rule entirely


def test_is_technical_word():
    from app.services.retrieval import is_technical_word, technical_query_groups
    for word in ["O(V+E)", "snake_case", "HS256", "nx.bfs_edges(G)", "U+FEFF"]:
        assert is_technical_word(word), word
    for word in ["capital", "Australia", "fRance", "complexity?", "8", "79", "Breadth-First", "What", "BFS", "(BFS)?"]:
        assert not is_technical_word(word), word
    assert technical_query_groups("What is the complexity O(V+E)?") == [
        frozenset(t for t in retrieval.bm25_tokenize("O(V+E)") if t not in retrieval.QUERY_STOP_WORDS)
    ]
    assert technical_query_groups("What is the capital of Australia?") == []


def test_technical_word_match_alone_qualifies():
    from app.services.retrieval import meets_term_coverage
    groups = [frozenset({"complexity"}), frozenset({"o(v+e)"})]
    technical = [frozenset({"o(v+e)"})]
    assert meets_term_coverage(groups, ["o(v+e)"], 0.5, technical)
    assert not meets_term_coverage(groups, ["complexity"], 0.5, technical)


@pytest.mark.asyncio
async def test_one_incidental_word_does_not_satisfy_a_two_word_question(monkeypatch):
    # Regression for "What is the capital of Australia?" matching a style guide's
    # "all capital letters": 1 of 2 meaningful words must not be enough.
    _use_corpus(monkeypatch, {
        "p-style": _payload("docC", 0, "Constants are written in all capital letters with underscores."),
    })
    results = await run("What is the capital of Australia?", {}, strategy="hybrid")
    assert "p-style" not in [r["chunk_id"] for r in results]

    _use_corpus(monkeypatch, {
        "p-geo": _payload("docC", 1, "Canberra is the capital of Australia."),
    })
    results = await run("What is the capital of Australia?", {}, strategy="hybrid")
    assert "p-geo" in [r["chunk_id"] for r in results]


@pytest.mark.asyncio
async def test_stopword_only_overlap_does_not_add_bm25_candidates():
    # Every chunk contains "the"/"is", but those are not meaningful terms.
    results = await run("What is the?", {}, strategy="hybrid")
    assert list(results) == []


@pytest.mark.asyncio
async def test_hybrid_respects_document_filter():
    results = await run("Laplacian eigenvalue BFS", {"p-fied": 0.6, "p-bfs": 0.6, "p-math": 0.55},
                        strategy="hybrid", document_id="docB")
    assert results and {r["metadata"]["document_id"] for r in results} == {"docB"}


@pytest.mark.asyncio
async def test_hybrid_respects_top_k_and_is_deterministic():
    scores = {"p-adj": 0.6, "p-bfs": 0.59, "p-fied": 0.58, "p-dfs": 0.57, "p-math": 0.56}
    first = await run("matrix Laplacian BFS DFS Fiedler", scores, strategy="hybrid", top_k=2)
    again = await run("matrix Laplacian BFS DFS Fiedler", scores, strategy="hybrid", top_k=2)
    assert len(first) == 2
    assert list(first) == list(again)


@pytest.mark.asyncio
async def test_hybrid_matches_math_italic_symbols_via_nfkc():
    # The source PDF uses mathematical italic letters (𝐿, 𝐷, 𝐴); plain-ASCII
    # queries must still match them lexically.
    results = await run("L = D - A unnormalized", {}, strategy="hybrid")
    assert results[0]["chunk_id"] == "p-math"


@pytest.mark.asyncio
async def test_hybrid_falls_back_to_dense_when_bm25_unavailable(monkeypatch):
    def broken(*a, **k):
        raise bm25_store.BM25StoreError("index unavailable")

    monkeypatch.setattr(bm25_store, "search", broken)
    scores = {"p-bfs": 0.62, "p-adj": 0.55}
    hybrid = await run("What is BFS?", scores, strategy="hybrid")
    dense = await run("What is BFS?", scores, strategy="dense")
    assert hybrid.strategy == "dense"
    assert "unavailable" in hybrid.note
    assert list(hybrid) == list(dense)


def test_meaningful_query_terms():
    assert meaningful_query_terms("What is the capital of France?") == ["capital", "france"]
    assert meaningful_query_terms("What is a degree matrix?") == ["degree", "matrix"]
    assert "o(v+e)" in meaningful_query_terms("Explain O(V+E)")
    assert meaningful_query_terms("What is the?") == []
    assert meaningful_query_terms("What is L?") == ["l"]
    assert meaningful_query_terms("what is the capital of fRance?") == ["capital", "france", "rance"]


# ------------------------------------------------------------------------ API

def _api_patches(scores):
    embed_patch, search_patch = dense_scores(scores)
    gen_patch = patch("app.api.rag.generate_text", new=AsyncMock(return_value="BFS uses a Queue [Source 1]."))
    log_patch = patch("app.api.rag.log_activity")
    return embed_patch, search_patch, gen_patch, log_patch


def test_rag_ask_hybrid_reports_strategy_and_fusion_fields():
    e, s, g, l = _api_patches({"p-bfs": 0.7})
    with e, s, g as gen, l as log:
        response = client.post("/api/rag/ask", json={"query": "What is BFS?", "strategy": "hybrid"})
    assert response.status_code == 200
    data = response.json()
    assert data["retrieval_strategy"] == "hybrid"
    assert data["retrieval_latency"] >= 0
    src = data["sources"][0]
    assert src["dense_rank"] == 1 and src["bm25_rank"] == 1 and src["rrf_score"] > 0
    assert src["metadata"]["filename"] == "docA.pdf"
    prompt = gen.call_args[1]["prompt"]
    assert "[Source 1]\nFilename: docA.pdf" in prompt
    assert log.call_args[1]["details"]["retrieval_strategy"] == "hybrid"


def test_rag_ask_default_reports_dense():
    e, s, g, l = _api_patches({"p-bfs": 0.7})
    with e, s, g, l:
        data = client.post("/api/rag/ask", json={"query": "What is BFS?"}).json()
    assert data["retrieval_strategy"] == "dense"
    assert data["sources"][0]["rrf_score"] is None


def test_rag_ask_hybrid_unanswerable_returns_fallback_answer():
    e, s, g, l = _api_patches({"p-adj": 0.4})
    with e, s, g as gen, l:
        data = client.post("/api/rag/ask",
                           json={"query": "What is the capital of France?", "strategy": "hybrid"}).json()
    assert data["sources"] == []
    assert "could not find" in data["answer"]
    assert data["retrieval_strategy"] == "hybrid"
    gen.assert_not_called()


def test_invalid_strategy_rejected_by_api():
    response = client.post("/api/rag/ask", json={"query": "q", "strategy": "sparse"})
    assert response.status_code == 422
    response = client.post("/api/retrieval/search", json={"query": "q", "strategy": "sparse"})
    assert response.status_code == 422


def test_retrieval_search_hybrid():
    e, s = dense_scores({"p-adj": 0.56, "p-bfs": 0.41})
    with e, s:
        data = client.post("/api/retrieval/search",
                           json={"query": "O(V+E) complexity", "strategy": "hybrid"}).json()
    assert data["retrieval_strategy"] == "hybrid"
    assert any(r["bm25_rank"] == 1 and r["metadata"]["chunk_index"] == 1 for r in data["results"])
