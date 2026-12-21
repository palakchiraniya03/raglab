import pytest

from app.services.fusion import reciprocal_rank_fusion, DEFAULT_RRF_K


def item(cid, text=None, **meta):
    return {"id": cid, "text": text or f"text-{cid}", "metadata": {"filename": f"{cid}.txt", **meta}}


def test_default_k_is_60():
    assert DEFAULT_RRF_K == 60
    out = reciprocal_rank_fusion([[item("a")]])
    assert out[0]["rrf_score"] == pytest.approx(1 / 61)


def test_scores_for_chunk_in_both_lists():
    dense = [item("a"), item("b")]
    bm25 = [item("b"), item("c")]
    out = reciprocal_rank_fusion([dense, bm25], names=["dense", "bm25"])
    by_id = {r["id"]: r for r in out}

    assert by_id["a"]["rrf_score"] == pytest.approx(1 / 61)
    assert by_id["b"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["c"]["rrf_score"] == pytest.approx(1 / 62)
    assert by_id["b"]["ranks"] == {"dense": 2, "bm25": 1}
    assert by_id["a"]["ranks"] == {"dense": 1}
    assert [r["id"] for r in out] == ["b", "a", "c"]


def test_deduplicates_across_lists():
    out = reciprocal_rank_fusion([[item("a"), item("b")], [item("a"), item("b")]])
    assert [r["id"] for r in out] == ["a", "b"]


def test_duplicates_within_single_list_count_once_at_best_rank():
    out = reciprocal_rank_fusion([[item("a"), item("b"), item("a")]], names=["x"])
    by_id = {r["id"]: r for r in out}
    assert by_id["a"]["rrf_score"] == pytest.approx(1 / 61)
    assert by_id["a"]["ranks"] == {"x": 1}
    assert by_id["b"]["ranks"] == {"x": 2}   # the repeated 'a' does not consume a rank
    assert len(out) == 2


def test_preserves_content_and_metadata_first_list_wins():
    dense = [item("a", text="dense text", page=3)]
    bm25 = [item("a", text="bm25 text", page=99)]
    out = reciprocal_rank_fusion([dense, bm25])
    assert out[0]["text"] == "dense text"
    assert out[0]["metadata"]["page"] == 3
    assert out[0]["metadata"]["filename"] == "a.txt"


def test_inputs_not_mutated():
    dense = [item("a")]
    reciprocal_rank_fusion([dense, [item("a")]])
    assert "rrf_score" not in dense[0]
    assert "ranks" not in dense[0]


def test_configurable_k():
    out = reciprocal_rank_fusion([[item("a")]], k=10)
    assert out[0]["rrf_score"] == pytest.approx(1 / 11)
    out0 = reciprocal_rank_fusion([[item("a")]], k=0)
    assert out0[0]["rrf_score"] == pytest.approx(1.0)


def test_negative_k_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[item("a")]], k=-1)


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    out = reciprocal_rank_fusion([[], [item("a")]])
    assert [r["id"] for r in out] == ["a"]


def test_top_k_limits_results():
    out = reciprocal_rank_fusion([[item("a"), item("b"), item("c")]], top_k=2)
    assert [r["id"] for r in out] == ["a", "b"]
    assert reciprocal_rank_fusion([[item("a")]], top_k=0) == []


def test_deterministic_tie_break_by_best_rank_then_id():
    # a and b tie on score (each rank 1 in one list); equal best rank -> id order.
    out = reciprocal_rank_fusion([[item("b")], [item("a")]])
    assert [r["id"] for r in out] == ["a", "b"]
    # Repeated calls give identical output.
    again = reciprocal_rank_fusion([[item("b")], [item("a")]])
    assert [r["id"] for r in again] == [r["id"] for r in out]


def test_missing_id_raises():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[{"text": "no id"}]])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[{"id": "", "text": "blank id"}]])


def test_names_length_mismatch_raises():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[item("a")]], names=["x", "y"])


def test_custom_id_key():
    out = reciprocal_rank_fusion([[{"cid": "a"}], [{"cid": "a"}]], id_key="cid")
    assert len(out) == 1
    assert out[0]["rrf_score"] == pytest.approx(2 / 61)
