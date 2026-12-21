import asyncio
import logging
import math
import re
import time
from typing import List, Dict, Any, Optional

from app.services.embeddings import embed_text, EmbeddingError
from app.services.vector_storage import search_vectors, VectorStorageError
from app.services import bm25_store, reranker
from app.services.bm25 import tokenize as bm25_tokenize
from app.services.fusion import reciprocal_rank_fusion

logger = logging.getLogger("raglab.retrieval")

STRATEGIES = ("dense", "hybrid", "hybrid_rerank")


class RetrievalError(Exception):
    pass


class RetrievalResults(list):
    """A list of result dicts that also records how they were retrieved.

    ``strategy`` is the strategy actually used; ``note`` explains a fallback
    (e.g. hybrid requested but the BM25 index was unavailable, or reranking
    failed). ``rerank_latency`` (seconds) is set whenever reranking was attempted.
    """

    def __init__(self, items=(), strategy: str = "dense", note: Optional[str] = None,
                 rerank_latency: Optional[float] = None):
        super().__init__(items)
        self.strategy = strategy
        self.note = note
        self.rerank_latency = rerank_latency


STOP_WORDS = {"what", "is", "the", "of", "a", "an", "are", "was", "were",
              "to", "in", "on", "for", "and", "or", "how", "why", "which"}

# Words that carry no topical meaning in a question. A BM25 candidate must
# contain at least one query term outside this set, so that a question with no
# real overlap with the documents (e.g. "What is the capital of France?")
# yields no lexical candidates and the system can still refuse.
QUERY_STOP_WORDS = STOP_WORDS | {
    "do", "does", "did", "be", "been", "being", "can", "could", "would", "should",
    "it", "its", "this", "that", "these", "those", "with", "by", "from", "as", "at",
    "about", "between", "into", "me", "you", "your", "i", "we", "tell", "give",
    "explain", "describe", "define", "definition", "mean", "means", "meaning",
    "who", "when", "where", "there", "their", "they", "has", "have", "had", "not",
}


def _calculate_lexical_boost(query: str, chunk_text: str) -> float:
    """
    Calculates a small lexical relevance boost based on the fraction of
    meaningful query tokens that appear in the chunk text.
    """
    from app.config import settings

    query_clean = re.sub(r'[^\w\s]', '', query.lower())
    chunk_clean = re.sub(r'[^\w\s]', '', chunk_text.lower())

    query_tokens = {w for w in query_clean.split() if len(w) >= 3 and w not in STOP_WORDS}
    if not query_tokens:
        return 0.0

    chunk_tokens = set(chunk_clean.split())
    overlap = len(query_tokens.intersection(chunk_tokens))

    return (overlap / len(query_tokens)) * settings.LEXICAL_BOOST_WEIGHT


def query_term_groups(query: str) -> List[frozenset]:
    """One group of meaningful BM25 tokens per meaningful query word.

    "Breadth-First Search (BFS)?" -> [{breadth-first, breadth, first}, {search}, {bfs}].
    Words consisting only of stop words are dropped; repeated words count once.
    """
    groups = []
    for word in query.split():
        tokens = frozenset(t for t in bm25_tokenize(word) if t not in QUERY_STOP_WORDS)
        if tokens and tokens not in groups:
            groups.append(tokens)
    return groups


def meaningful_query_terms(query: str) -> List[str]:
    """BM25 tokens of the query that are not question/stop words."""
    return sorted({t for t in bm25_tokenize(query) if t not in QUERY_STOP_WORDS})


def term_coverage(groups: List[frozenset], chunk_terms) -> float:
    """Fraction of meaningful query words with at least one token in ``chunk_terms``."""
    if not groups:
        return 0.0
    chunk_terms = set(chunk_terms)
    return sum(1 for g in groups if g & chunk_terms) / len(groups)


_EDGE_PUNCTUATION = "?!.,;:\"'()[]{}"


def is_technical_word(word: str) -> bool:
    """True for query words that are distinctive on their own: identifiers and
    expressions such as ``O(V+E)``, ``snake_case`` or ``HS256``. Ordinary words,
    plain numbers and bare acronyms (``BFS``) are not technical."""
    core = word.strip(_EDGE_PUNCTUATION)
    if not core or not any(ch.isalpha() for ch in core):
        return False
    return any(not ch.isalnum() or ch.isdigit() for ch in core) and not core.replace("-", "").isalpha()


def technical_query_groups(query: str) -> List[frozenset]:
    """The groups of :func:`query_term_groups` that come from technical words."""
    groups = []
    for word in query.split():
        if not is_technical_word(word):
            continue
        tokens = frozenset(t for t in bm25_tokenize(word) if t not in QUERY_STOP_WORDS)
        if tokens and tokens not in groups:
            groups.append(tokens)
    return groups


def meets_term_coverage(groups: List[frozenset], chunk_terms, min_coverage: float,
                        technical_groups: Optional[List[frozenset]] = None) -> bool:
    """Whether a BM25-only chunk covers enough of the question's meaningful words.

    A chunk matching a technical word (see :func:`is_technical_word`) always
    qualifies. Otherwise at least ``min_coverage`` of the words must match, and
    for a question with two or more meaningful words at least two must match.
    Without that floor a two-word question such as "capital of Australia" is
    satisfied by one incidental word ("all capital letters"), because 1 of 2 is
    already 50%. A ``min_coverage`` of 0 disables the rule.
    """
    if not groups:
        return False
    chunk_terms = set(chunk_terms)
    if any(g & chunk_terms for g in (technical_groups or [])):
        return True
    matched = sum(1 for g in groups if g & chunk_terms)
    if min_coverage <= 0:
        return True  # rule disabled
    needed = max(math.ceil(min_coverage * len(groups) - 1e-9), min(2, len(groups)))
    return matched >= needed


def resolve_strategy(strategy: Optional[str]) -> str:
    from app.config import settings
    resolved = (strategy or settings.RETRIEVAL_STRATEGY or "dense").lower()
    if resolved not in STRATEGIES:
        raise RetrievalError(
            f"Unknown retrieval strategy '{resolved}'. Expected one of: {', '.join(STRATEGIES)}"
        )
    return resolved


async def search_chunks(
    query: str,
    top_k: int = 5,
    document_id: Optional[str] = None,
    strategy: Optional[str] = None,
) -> RetrievalResults:
    """
    Retrieve the top_k most relevant chunks for a query.

    strategy:
        "dense"  - embeds the query and searches Qdrant (original behaviour).
        "hybrid" - dense candidates + BM25 candidates fused with Reciprocal
                   Rank Fusion. Falls back to dense if BM25 is unavailable.
        "hybrid_rerank" - the top RERANK_CANDIDATES fused hybrid results are
                   reordered by a cross-encoder. Falls back to hybrid (and says
                   so) if the reranker is unavailable.
        None     - use settings.RETRIEVAL_STRATEGY (default "dense").
    """
    if not query or not query.strip():
        raise RetrievalError("Query cannot be empty")

    if top_k <= 0:
        raise RetrievalError("top_k must be a positive integer")

    resolved = resolve_strategy(strategy)

    # Embed query
    try:
        query_vector = await embed_text(query)
    except EmbeddingError as e:
        raise RetrievalError(f"Embedding failed: {str(e)}")

    if resolved == "hybrid":
        return _hybrid_search(query, query_vector, top_k, document_id)

    if resolved == "hybrid_rerank":
        return await _hybrid_rerank_search(query, query_vector, top_k, document_id)

    return RetrievalResults(
        [item for _, item in _dense_search(query, query_vector, top_k, document_id)],
        strategy="dense",
    )


def _dense_search(query: str, query_vector: List[float], top_k: int,
                  document_id: Optional[str]) -> List[tuple]:
    """Original dense retrieval. Returns (qdrant_hit, formatted_result) pairs,
    threshold-filtered and sorted by final score descending."""
    # Search vector store
    try:
        raw_results = search_vectors(query_vector=query_vector, top_k=top_k, document_id=document_id)
    except VectorStorageError as e:
        raise RetrievalError(f"Vector search failed: {str(e)}")

    # Format results
    from app.config import settings

    formatted_results = []

    for hit in raw_results:
        payload = hit.payload or {}
        text = payload.get("text", "")

        lexical_boost = _calculate_lexical_boost(query, text)
        final_score = hit.score + lexical_boost

        if final_score < settings.RETRIEVAL_SCORE_THRESHOLD:
            continue

        # Build metadata excluding 'text'
        metadata = {k: v for k, v in payload.items() if k != "text"}

        formatted_results.append((hit, {
            "text": text,
            # Returning final_score as 'score' so that it correctly passes RAG boundaries
            # downstream which expect score >= 0.50
            "score": final_score,
            "semantic_score": hit.score,
            "lexical_boost": lexical_boost,
            "final_score": final_score,
            "selected": final_score >= settings.RETRIEVAL_SCORE_THRESHOLD,
            "metadata": metadata
        }))

    # Re-sort by final_score descending since lexical boosts might alter ordering
    formatted_results.sort(key=lambda x: x[1]["score"], reverse=True)

    return formatted_results


def _hybrid_search(query: str, query_vector: List[float], top_k: int,
                   document_id: Optional[str]) -> RetrievalResults:
    """Dense + BM25 candidates fused with RRF.

    * Dense candidates keep the existing relevance threshold.
    * BM25 candidates must contain at least one meaningful query term; those
      not also found by dense search must cover HYBRID_MIN_TERM_COVERAGE of
      the question's meaningful words.
    * Results are deduplicated by chunk id (the Qdrant point id); text and
      metadata come from the original result, so citations are unchanged.
    """
    from app.config import settings

    pool = max(top_k, settings.HYBRID_CANDIDATE_POOL)

    dense_items = []
    for hit, item in _dense_search(query, query_vector, pool, document_id):
        dense_items.append({**item, "id": str(hit.id)})

    required = meaningful_query_terms(query)
    try:
        # Over-fetch so the coverage filter below cannot starve the pool.
        bm25_hits = bm25_store.search(
            query, top_k=pool * 4, document_id=document_id, required_terms=required
        ) if required else []
    except Exception as e:  # BM25 problems must never break answering: degrade to dense
        note = f"Hybrid search unavailable (BM25 index error: {e}); used dense retrieval."
        logger.warning(note)
        return RetrievalResults(
            [{k: v for k, v in item.items() if k != "id"} for item in dense_items[:top_k]],
            strategy="dense",
            note=note,
        )

    # Chunks dense search also found are always kept. A chunk only BM25 found
    # must cover enough of the question's meaningful words; this stops a single
    # incidental keyword from pulling unrelated chunks into the context.
    dense_ids = {item["id"] for item in dense_items}
    groups = query_term_groups(query)
    technical = technical_query_groups(query)
    bm25_items = []
    for hit in bm25_hits:
        if hit["id"] not in dense_ids and \
                not meets_term_coverage(groups, hit["matched_terms"], settings.HYBRID_MIN_TERM_COVERAGE,
                                        technical):
            continue
        bm25_items.append({
            "id": hit["id"],
            "text": hit["text"],
            "metadata": hit["metadata"],
            "bm25_score": hit["score"],
        })
        if len(bm25_items) == pool:
            break
    bm25_scores = {item["id"]: item["bm25_score"] for item in bm25_items}

    fused = reciprocal_rank_fusion(
        [dense_items, bm25_items],
        k=settings.RRF_K,
        names=["dense", "bm25"],
        top_k=top_k,
    )

    results = []
    for entry in fused:
        ranks = entry["ranks"]
        rrf_score = entry["rrf_score"]
        results.append({
            "text": entry["text"],
            "score": rrf_score,
            "semantic_score": entry.get("semantic_score"),
            "lexical_boost": entry.get("lexical_boost"),
            "final_score": rrf_score,
            "selected": True,
            "dense_rank": ranks.get("dense"),
            "bm25_rank": ranks.get("bm25"),
            "bm25_score": bm25_scores.get(entry["id"]),
            "rrf_score": rrf_score,
            "chunk_id": entry["id"],
            "metadata": entry["metadata"],
        })

    return RetrievalResults(results, strategy="hybrid")


async def _hybrid_rerank_search(query: str, query_vector: List[float], top_k: int,
                                document_id: Optional[str]) -> RetrievalResults:
    """Hybrid retrieval, then a cross-encoder reorders the top candidates.

    * Candidates are the top ``max(top_k, RERANK_CANDIDATES)`` fused hybrid
      results, so the candidate set (and its coverage rules) is exactly what the
      plain hybrid strategy produces.
    * The reranker only reorders; it never adds chunks. Results keep their hybrid
      diagnostics and gain ``rerank_score``, ``rerank_rank`` and ``hybrid_rank``.
    * If reranking fails for any reason the plain hybrid top_k is returned with
      ``strategy == "hybrid"`` and an explanatory note, so a fallback is never
      reported as a successful rerank. If hybrid itself had already degraded to
      dense (BM25 unavailable) there is nothing to rerank and that result is
      returned as is.
    """
    from app.config import settings

    candidate_count = max(top_k, settings.RERANK_CANDIDATES)
    candidates = _hybrid_search(query, query_vector, candidate_count, document_id)

    if candidates.strategy != "hybrid":
        note = f"{candidates.note} Reranking was not applied." if candidates.note else "Reranking was not applied."
        return RetrievalResults(list(candidates)[:top_k], strategy=candidates.strategy, note=note)

    items = list(candidates)
    if not items:
        return RetrievalResults([], strategy="hybrid_rerank")

    start = time.perf_counter()
    try:
        scores = await asyncio.to_thread(reranker.rerank, query, [item["text"] for item in items])
    except Exception as e:  # RerankerError, or anything unexpected: never break answering
        elapsed = time.perf_counter() - start
        note = f"Reranking unavailable ({e}); used hybrid retrieval."
        logger.warning(note)
        return RetrievalResults(items[:top_k], strategy="hybrid", note=note, rerank_latency=elapsed)
    elapsed = time.perf_counter() - start

    # Highest score first; ties keep the hybrid (RRF) order so results are deterministic.
    order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    results = []
    for new_rank, i in enumerate(order[:top_k], start=1):
        results.append({
            **items[i],
            "score": scores[i],
            "final_score": scores[i],
            "rerank_score": scores[i],
            "rerank_rank": new_rank,
            "hybrid_rank": i + 1,
        })
    return RetrievalResults(results, strategy="hybrid_rerank", rerank_latency=elapsed)
