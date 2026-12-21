import json
import os

import pytest

from app.services.bm25 import BM25Index, BM25IndexError, TOKENIZER_VERSION, tokenize


def chunk(cid, text, **meta):
    return {"id": cid, "text": text, "metadata": {"filename": "f.txt", "chunk_index": 0, **meta}}


# ---------------------------------------------------------------- tokenizer

def test_tokenize_empty_inputs():
    assert tokenize("") == []
    assert tokenize(None) == []
    assert tokenize("   \n\t ") == []
    assert tokenize("!!! ... ---") == []


def test_tokenize_case_insensitive_abbreviations():
    assert "bfs" in tokenize("BFS")
    assert "gcn" in tokenize("A GCN layer")
    assert tokenize("BFS") == tokenize("bfs")


def test_tokenize_big_o_expression():
    toks = tokenize("Runs in O(V+E) time")
    assert "o(v+e)" in toks
    assert {"o", "v", "e", "time"} <= set(toks)


def test_tokenize_math_identifiers():
    toks = tokenize("A_i,j = 1 and D_i,i = deg(v_i)")
    assert "a_i" in toks and "a" in toks and "i" in toks and "j" in toks
    assert "deg(v_i)" in toks and "deg" in toks and "v_i" in toks and "v" in toks


def test_tokenize_keeps_single_letter_symbols():
    toks = tokenize("L = D - A")
    assert {"l", "d", "a"} <= set(toks)


def test_tokenize_punctuation_heavy_expression():
    toks = tokenize("L_N = D^(-1/2) L D^(-1/2) = I - D^(-1/2) A D^(-1/2)")
    assert {"l_n", "l", "n", "d", "1", "2", "i", "a"} <= set(toks)


def test_tokenize_hyphenated_terms():
    toks = tokenize("Breadth-First Search explores layer-by-layer")
    assert "breadth-first" in toks and "breadth" in toks and "first" in toks
    assert "layer-by-layer" in toks and "layer" in toks


def test_tokenize_camel_case():
    toks = tokenize("call toArray() on it")
    assert "toarray" in toks and "to" in toks and "array" in toks
    # Acronyms are not split.
    assert tokenize("BFS") == ["bfs"]


def test_tokenize_camel_case_skips_single_letter_fragments():
    # Regression: the typo "fRance" produced the token "f", which matched the
    # symbol F in an unrelated formula and returned sources for an
    # unanswerable question.
    toks = tokenize("capital of fRance?")
    assert "f" not in toks
    assert "france" in toks
    # Whole single-letter symbols are still kept.
    assert "f" in tokenize("M = (Q, F)")


def test_tokenize_unicode_and_nfkc():
    assert "λ2" in tokenize("The value λ2 is the Fiedler value")
    assert "fi" in tokenize("ﬁ")  # NFKC folds the ligature


def test_tokenize_preserves_repeats_for_term_frequency():
    assert tokenize("queue queue queue").count("queue") == 3


# ------------------------------------------------------------------ indexing

@pytest.fixture
def index():
    idx = BM25Index()
    idx.add_document("docA", [
        chunk("a0", "The adjacency matrix A encodes edges between vertices."),
        chunk("a1", "BFS explores layer-by-layer using a queue, in O(V+E) time."),
    ])
    idx.add_document("docB", [
        chunk("b0", "The Fiedler value is the second smallest eigenvalue of the Laplacian."),
        chunk("b1", "DFS uses a stack or recursion and backtracking."),
    ])
    return idx


def test_counts_and_ids(index):
    assert index.num_chunks == 4
    assert index.num_documents == 2
    assert index.document_ids() == ["docA", "docB"]
    assert index.chunk_ids("docA") == ["a0", "a1"]
    assert index.chunk_ids() == ["a0", "a1", "b0", "b1"]
    assert index.has_document("docA") and index.has_chunk("b1")
    assert not index.has_document("nope")


def test_search_ranks_exact_keyword_first(index):
    results = index.search("Fiedler eigenvalue")
    assert results[0]["id"] == "b0"
    assert results[0]["document_id"] == "docB"
    assert results[0]["score"] > 0


def test_search_reports_matched_terms(index):
    result = index.search("queue stack BFS", top_k=1)[0]
    assert result["id"] == "a1"
    assert result["matched_terms"] == ["bfs", "queue"]   # sorted; "stack" is not in a1


def test_search_preserves_text_and_metadata(index):
    results = index.search("queue", top_k=1)
    assert results[0]["id"] == "a1"
    assert results[0]["text"].startswith("BFS explores")
    assert results[0]["metadata"] == {"filename": "f.txt", "chunk_index": 0}


def test_search_technical_terms(index):
    assert index.search("BFS")[0]["id"] == "a1"
    assert index.search("O(V+E)")[0]["id"] == "a1"
    assert index.search("layer by layer queue")[0]["id"] == "a1"


def test_search_document_filter(index):
    only_b = index.search("stack matrix", document_id="docB")
    assert {r["document_id"] for r in only_b} == {"docB"}
    assert index.search("matrix", document_id="docB") == []


def test_search_scores_independent_of_document_filter(index):
    all_scores = {r["id"]: r["score"] for r in index.search("queue")}
    filtered = {r["id"]: r["score"] for r in index.search("queue", document_id="docA")}
    assert filtered["a1"] == pytest.approx(all_scores["a1"])


def test_search_empty_and_unmatched_queries(index):
    assert index.search("") == []
    assert index.search("   ") == []
    assert index.search("zzzzunknownterm") == []
    assert index.search("queue", top_k=0) == []
    assert BM25Index().search("anything") == []


def test_search_top_k_and_min_score(index):
    assert len(index.search("the", top_k=1)) == 1
    top = index.search("queue")[0]["score"]
    assert index.search("queue", min_score=top + 1.0) == []


def test_required_terms_filter(index):
    # "the" matches several chunks; requiring "fiedler" keeps only b0.
    assert [r["id"] for r in index.search("the fiedler", required_terms=["fiedler"])] == ["b0"]
    # Required term absent from the corpus -> nothing, even if other terms match.
    assert index.search("the matrix", required_terms=["france"]) == []
    # Empty required set matches nothing.
    assert index.search("matrix", required_terms=[]) == []
    # None means no filter.
    assert index.search("matrix", required_terms=None)[0]["id"] == "a0"


def test_required_terms_applied_before_top_k():
    idx = BM25Index()
    # Many chunks score high on "graph"; the only chunk with "rare" scores lowest overall.
    chunks = [chunk(f"c{i}", "graph graph graph graph") for i in range(10)]
    chunks.append(chunk("z", "graph rare"))
    idx.add_document("d", chunks)
    results = idx.search("graph rare", top_k=1, required_terms=["rare"])
    assert [r["id"] for r in results] == ["z"]


def test_search_is_deterministic():
    idx = BM25Index()
    idx.add_document("d", [chunk("c2", "same words here"), chunk("c1", "same words here")])
    ids = [r["id"] for r in idx.search("same words")]
    assert ids == ["c1", "c2"]  # equal score -> ordered by id
    assert ids == [r["id"] for r in idx.search("same words")]


def test_rare_term_outweighs_common_term():
    idx = BM25Index()
    idx.add_document("d", [
        chunk("c0", "graph graph graph common"),
        chunk("c1", "graph common"),
        chunk("c2", "graph common fiedler"),
        chunk("c3", "graph common"),
    ])
    assert idx.search("fiedler graph")[0]["id"] == "c2"


# ---------------------------------------------------- add / remove / replace

def test_remove_document_removes_all_chunks(index):
    assert index.remove_document("docA") == 2
    assert not index.has_document("docA")
    assert index.num_chunks == 2
    assert index.search("adjacency matrix") == []
    assert index.search("Fiedler")[0]["id"] == "b0"   # other doc unaffected


def test_remove_unknown_document_is_noop(index):
    assert index.remove_document("ghost") == 0
    assert index.num_chunks == 4


def test_replace_document_leaves_no_stale_chunks(index):
    index.add_document("docA", [chunk("a9", "Completely new text about spectral clustering.")])
    assert index.chunk_ids("docA") == ["a9"]
    assert index.num_chunks == 3
    assert index.search("adjacency") == []
    assert index.search("BFS") == []
    assert index.search("spectral")[0]["id"] == "a9"


def test_duplicate_chunk_ids_within_call_do_not_duplicate(index):
    idx = BM25Index()
    n = idx.add_document("d", [chunk("x", "first version"), chunk("x", "second version")])
    assert n == 1
    assert idx.num_chunks == 1
    assert idx.search("first") == []
    assert idx.search("second")[0]["id"] == "x"


def test_readding_same_document_is_idempotent(index):
    before = index.search("queue")
    index.add_document("docA", [
        chunk("a0", "The adjacency matrix A encodes edges between vertices."),
        chunk("a1", "BFS explores layer-by-layer using a queue, in O(V+E) time."),
    ])
    assert index.num_chunks == 4
    assert index.search("queue") == before


def test_chunk_id_moves_between_documents(index):
    index.add_document("docC", [chunk("a0", "moved chunk about hashing")])
    assert index.chunk_ids("docC") == ["a0"]
    assert index.chunk_ids("docA") == ["a1"]
    assert index.num_chunks == 4
    assert index.search("adjacency") == []


def test_removal_keeps_statistics_consistent(index):
    index.remove_document("docA")
    index.remove_document("docB")
    assert index.num_chunks == 0 and index.num_documents == 0
    assert index._total_length == 0 and index._postings == {}


def test_add_validation():
    idx = BM25Index()
    with pytest.raises(ValueError):
        idx.add_document("", [chunk("a", "x")])
    with pytest.raises(ValueError):
        idx.add_document("d", [{"text": "no id"}])
    with pytest.raises(ValueError):
        idx.add_document("d", [{"id": "a", "text": 123}])
    assert idx.add_document("d", []) == 0
    assert idx.num_documents == 0


def test_empty_text_chunk_is_stored_but_never_matches():
    idx = BM25Index()
    idx.add_document("d", [chunk("e", ""), chunk("f", "hello world")])
    assert idx.num_chunks == 2
    assert [r["id"] for r in idx.search("hello")] == ["f"]


def test_constructor_validation():
    with pytest.raises(ValueError):
        BM25Index(k1=-1)
    with pytest.raises(ValueError):
        BM25Index(b=1.5)


# --------------------------------------------------------------- persistence

def test_save_and_load_round_trip(index, tmp_path):
    path = str(tmp_path / "idx" / "index.json")   # parent dir is created
    index.save(path)
    loaded = BM25Index.load(path)

    assert loaded.num_chunks == index.num_chunks
    assert loaded.document_ids() == index.document_ids()
    for q in ["queue", "Fiedler eigenvalue", "O(V+E)", "adjacency matrix"]:
        assert loaded.search(q) == index.search(q)


def test_saved_format_is_documented_json(index, tmp_path):
    path = str(tmp_path / "index.json")
    index.save(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["version"] == 1 and data["tokenizer_version"] == TOKENIZER_VERSION
    ids = [c["id"] for c in data["chunks"]]
    assert ids == sorted(ids)
    first = data["chunks"][0]
    assert set(first) == {"id", "document_id", "text", "metadata", "tf"}
    assert os.listdir(tmp_path) == ["index.json"]   # no leftover temp files


def test_save_is_deterministic(index, tmp_path):
    p1, p2 = str(tmp_path / "1.json"), str(tmp_path / "2.json")
    index.save(p1)
    index.save(p2)
    assert open(p1, "rb").read() == open(p2, "rb").read()


def test_load_missing_file_returns_empty_index(tmp_path):
    idx = BM25Index.load(str(tmp_path / "nope.json"))
    assert idx.num_chunks == 0


def test_loaded_index_supports_further_mutation(index, tmp_path):
    path = str(tmp_path / "index.json")
    index.save(path)
    loaded = BM25Index.load(path)
    loaded.remove_document("docA")
    loaded.add_document("docC", [chunk("c0", "graph convolutional network GCN")])
    assert loaded.search("GCN")[0]["id"] == "c0"
    assert loaded.search("adjacency") == []
    # Original file untouched until saved again.
    assert BM25Index.load(path).has_document("docA")


def test_unicode_survives_persistence(tmp_path):
    idx = BM25Index()
    idx.add_document("d", [chunk("u", "Algebraic connectivity λ2 of the graph")])
    path = str(tmp_path / "index.json")
    idx.save(path)
    assert BM25Index.load(path).search("λ2")[0]["id"] == "u"


def test_save_failure_leaves_existing_file_intact(index, tmp_path, monkeypatch):
    path = str(tmp_path / "index.json")
    index.save(path)
    original = open(path, "rb").read()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("app.services.bm25.json.dump", boom)
    with pytest.raises(OSError):
        index.save(path)
    assert open(path, "rb").read() == original
    assert os.listdir(tmp_path) == ["index.json"]


def _write(tmp_path, content):
    path = tmp_path / "index.json"
    path.write_text(content, encoding="utf-8")
    return str(path)


def _valid_payload():
    return {
        "version": 1,
        "tokenizer_version": TOKENIZER_VERSION,
        "chunks": [{"id": "c", "document_id": "d", "text": "hello", "metadata": {}, "tf": {"hello": 1}}],
    }


def test_load_valid_payload_baseline(tmp_path):
    path = _write(tmp_path, json.dumps(_valid_payload()))
    assert BM25Index.load(path).search("hello")[0]["id"] == "c"


@pytest.mark.parametrize("content", ["", "{not json", "[1, 2, 3]", "null", '"string"'])
def test_load_malformed_json_raises(tmp_path, content):
    with pytest.raises(BM25IndexError):
        BM25Index.load(_write(tmp_path, content))


def test_load_invalid_utf8_raises(tmp_path):
    path = tmp_path / "index.json"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(BM25IndexError):
        BM25Index.load(str(path))


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(version=999),
    lambda p: p.pop("version"),
    lambda p: p.update(tokenizer_version=TOKENIZER_VERSION - 1),   # older tokenizer: rebuild
    lambda p: p.update(tokenizer_version=TOKENIZER_VERSION + 1),
    lambda p: p.update(chunks="not a list"),
    lambda p: p.pop("chunks"),
    lambda p: p["chunks"].append("not an object"),
    lambda p: p["chunks"][0].pop("id"),
    lambda p: p["chunks"][0].update(id=""),
    lambda p: p["chunks"][0].update(document_id=None),
    lambda p: p["chunks"][0].update(text=5),
    lambda p: p["chunks"][0].update(metadata=[]),
    lambda p: p["chunks"][0].update(tf=[]),
    lambda p: p["chunks"][0].update(tf={"hello": "1"}),
    lambda p: p["chunks"][0].update(tf={"hello": 0}),
    lambda p: p["chunks"][0].update(tf={"hello": True}),
    lambda p: p["chunks"].append(dict(p["chunks"][0])),   # duplicate chunk id
])
def test_load_structurally_invalid_payload_raises(tmp_path, mutate):
    payload = _valid_payload()
    mutate(payload)
    with pytest.raises(BM25IndexError):
        BM25Index.load(_write(tmp_path, json.dumps(payload)))
