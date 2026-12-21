"""Reciprocal Rank Fusion (RRF).

Pure, dependency-free helper that merges several ranked result lists:

    RRF_score(d) = sum_i 1 / (k + rank_i(d))

Ranks are 1-based. Items are identified by ``id_key`` (default ``"id"``).
"""
from typing import Any, Dict, List, Mapping, Optional, Sequence

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Mapping[str, Any]]],
    k: int = DEFAULT_RRF_K,
    id_key: str = "id",
    names: Optional[Sequence[str]] = None,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Fuse ranked lists of chunk dicts into a single deduplicated ranking.

    Args:
        rankings: Ranked lists, best first. Each item is a mapping that has ``id_key``.
        k: RRF smoothing constant (must be >= 0). Default 60.
        id_key: Key holding the unique chunk id.
        names: Optional label per ranking (e.g. ``("dense", "bm25")``) used in the
            ``ranks`` output. Defaults to ``list_0``, ``list_1``, ...
        top_k: Optional cap on the number of fused results.

    Returns:
        New dicts (inputs are not mutated). Each is a shallow copy of the first
        occurrence of the chunk (earlier lists take precedence, so content and
        metadata are preserved from the original result) plus:
            ``rrf_score``: the fused score.
            ``ranks``: ``{name: 1-based rank}`` for each list the chunk appears in.
        Sorted by score descending; ties broken by best (lowest) rank in any
        list, then by id, so output is fully deterministic.

    If an id appears more than once inside a single list, only its best (first)
    position counts for that list.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be >= 0")
    if names is not None and len(names) != len(rankings):
        raise ValueError("names must have the same length as rankings")

    labels = list(names) if names is not None else [f"list_{i}" for i in range(len(rankings))]

    fused: Dict[str, Dict[str, Any]] = {}

    for label, ranking in zip(labels, rankings):
        seen_in_list = set()
        rank = 0
        for item in ranking or []:
            if id_key not in item or item[id_key] in (None, ""):
                raise ValueError(f"Ranked item is missing required key '{id_key}'")
            chunk_id = item[id_key]
            if chunk_id in seen_in_list:
                continue  # duplicate within one list: keep best (first) position only
            seen_in_list.add(chunk_id)
            rank += 1

            entry = fused.get(chunk_id)
            if entry is None:
                entry = dict(item)
                entry["rrf_score"] = 0.0
                entry["ranks"] = {}
                fused[chunk_id] = entry
            entry["rrf_score"] += 1.0 / (k + rank)
            entry["ranks"][label] = rank

    results = sorted(
        fused.values(),
        key=lambda e: (-e["rrf_score"], min(e["ranks"].values()), str(e[id_key])),
    )
    if top_k is not None:
        results = results[:top_k]
    return results
