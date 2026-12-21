"""Stage 2a: BM25 index lifecycle and synchronisation with Qdrant."""
import json
import os
import threading
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import bm25_store, vector_storage
from app.services.bm25 import BM25Index
from app.services.vector_storage import VectorStorageError


# ---------------------------------------------------------------- fixtures

@pytest.fixture(autouse=True)
def clean_store():
    bm25_store.configure_persistence(enabled=False)
    yield
    bm25_store.configure_persistence(enabled=False)


class FakeQdrant:
    """Stands in for vector_storage.scroll_all_points."""

    def __init__(self):
        self.points = {}      # point_id -> payload (incl. text)
        self.fail = False
        self.calls = []       # with_payload flag per call

    def put_document(self, document_id, texts, prefix=None):
        prefix = prefix or document_id
        chunks = []
        for i, text in enumerate(texts):
            pid = f"{prefix}-{i}"
            meta = {"document_id": document_id, "filename": f"{document_id}.txt",
                    "file_type": "txt", "page": None, "chunk_index": i,
                    "char_start": 0, "char_end": len(text)}
            self.points[pid] = {**meta, "text": text}
            chunks.append({"id": pid, "text": text, "metadata": meta})
        return chunks

    def delete_document(self, document_id):
        self.points = {k: v for k, v in self.points.items() if v.get("document_id") != document_id}

    def scroll(self, with_payload=True):
        self.calls.append(with_payload)
        if self.fail:
            raise VectorStorageError("qdrant down")
        return [(pid, dict(p) if with_payload else {}) for pid, p in sorted(self.points.items())]


@pytest.fixture
def fake_qdrant(monkeypatch):
    fake = FakeQdrant()
    monkeypatch.setattr(bm25_store, "scroll_all_points", fake.scroll)
    return fake


@pytest.fixture
def persisted(tmp_path):
    path = str(tmp_path / "bm25" / "index.json")
    bm25_store.configure_persistence(enabled=True, path=path)
    return path


def ids(index):
    return set(index.chunk_ids())


# ------------------------------------------------------ lazy load / rebuild

def test_nothing_loaded_until_first_use(fake_qdrant):
    fake_qdrant.put_document("d1", ["alpha"])
    assert bm25_store.status()["loaded"] is False
    assert fake_qdrant.calls == []          # status() does not trigger loading
    bm25_store.get_index()
    assert bm25_store.status()["loaded"] is True


def test_first_use_without_file_rebuilds_from_qdrant_and_persists(fake_qdrant, persisted):
    fake_qdrant.put_document("d1", ["graph laplacian", "fiedler value"])
    index = bm25_store.get_index()
    assert ids(index) == set(fake_qdrant.points)
    assert bm25_store.status()["last_rebuild_reason"] == "no persisted index"
    assert os.path.exists(persisted)
    assert BM25Index.load(persisted).chunk_ids() == index.chunk_ids()


def test_valid_persisted_index_is_loaded_without_rebuild(fake_qdrant, persisted):
    chunks = fake_qdrant.put_document("d1", ["graph laplacian", "fiedler value"])
    prebuilt = BM25Index()
    prebuilt.add_document("d1", chunks)
    prebuilt.save(persisted)

    index = bm25_store.get_index()
    assert ids(index) == set(fake_qdrant.points)
    assert fake_qdrant.calls == [False]     # only the cheap id-only validation scan
    assert bm25_store.status()["last_rebuild_reason"] is None


def test_index_is_not_reloaded_or_rebuilt_on_every_access(fake_qdrant, persisted):
    fake_qdrant.put_document("d1", ["alpha beta"])
    first = bm25_store.get_index()
    calls = len(fake_qdrant.calls)
    for _ in range(5):
        assert bm25_store.get_index() is first
        bm25_store.search("alpha", top_k=3)
    assert len(fake_qdrant.calls) == calls


def test_stale_persisted_index_is_rebuilt(fake_qdrant, persisted):
    old = fake_qdrant.put_document("d1", ["alpha"])
    prebuilt = BM25Index()
    prebuilt.add_document("d1", old)
    prebuilt.add_document("ghost", [{"id": "ghost-0", "text": "deleted elsewhere"}])
    prebuilt.save(persisted)
    fake_qdrant.put_document("d2", ["added while offline"])

    index = bm25_store.get_index()
    assert ids(index) == set(fake_qdrant.points)
    assert not index.has_document("ghost")
    assert bm25_store.status()["last_rebuild_reason"].startswith("stale persisted index")
    assert set(BM25Index.load(persisted).chunk_ids()) == set(fake_qdrant.points)


def test_invalid_persisted_index_is_rebuilt_and_rewritten(fake_qdrant, persisted):
    fake_qdrant.put_document("d1", ["alpha"])
    os.makedirs(os.path.dirname(persisted), exist_ok=True)
    with open(persisted, "w", encoding="utf-8") as f:
        f.write("{corrupted")

    index = bm25_store.get_index()
    assert ids(index) == set(fake_qdrant.points)
    assert bm25_store.status()["last_rebuild_reason"].startswith("invalid persisted index")
    with open(persisted, encoding="utf-8") as f:
        json.load(f)                         # file is valid again


def test_rebuild_skips_points_without_document_id(fake_qdrant):
    fake_qdrant.put_document("d1", ["alpha"])
    fake_qdrant.points["orphan"] = {"text": "no doc id"}
    index = bm25_store.get_index()
    assert ids(index) == {"d1-0"}


def test_rebuild_metadata_mirrors_qdrant_payload_without_text(fake_qdrant):
    fake_qdrant.put_document("d1", ["alpha beta"])
    result = bm25_store.search("alpha", top_k=1)[0]
    expected = {k: v for k, v in fake_qdrant.points["d1-0"].items() if k != "text"}
    assert result["metadata"] == expected
    assert result["text"] == "alpha beta"


def test_empty_qdrant_gives_empty_index(fake_qdrant):
    assert bm25_store.get_index().num_chunks == 0
    assert bm25_store.search("anything", top_k=5) == []


def test_unavailable_qdrant_on_load_raises_store_error(fake_qdrant):
    fake_qdrant.fail = True
    with pytest.raises(bm25_store.BM25StoreError):
        bm25_store.get_index()
    with pytest.raises(bm25_store.BM25StoreError):
        bm25_store.search("x", top_k=1)


def test_unverifiable_persisted_index_is_not_trusted(fake_qdrant, persisted):
    chunks = fake_qdrant.put_document("d1", ["alpha"])
    prebuilt = BM25Index()
    prebuilt.add_document("d1", chunks)
    prebuilt.save(persisted)
    fake_qdrant.fail = True
    with pytest.raises(bm25_store.BM25StoreError):
        bm25_store.get_index()
    assert bm25_store.status()["loaded"] is False


# -------------------------------------------------------- incremental sync

def test_index_and_remove_document_keep_index_consistent(fake_qdrant, persisted):
    fake_qdrant.put_document("d1", ["alpha"])
    bm25_store.get_index()

    chunks = fake_qdrant.put_document("d2", ["breadth-first search uses a queue"])
    assert bm25_store.index_document("d2", chunks) is True
    assert ids(bm25_store.get_index()) == set(fake_qdrant.points)
    assert bm25_store.search("queue", top_k=1)[0]["id"] == "d2-0"
    assert BM25Index.load(persisted).has_document("d2")

    fake_qdrant.delete_document("d2")
    assert bm25_store.remove_document("d2") is True
    assert ids(bm25_store.get_index()) == set(fake_qdrant.points)
    assert bm25_store.search("queue", top_k=1) == []
    assert not BM25Index.load(persisted).has_document("d2")


def test_replacing_document_leaves_no_stale_chunks(fake_qdrant):
    old = fake_qdrant.put_document("d1", ["old text one", "old text two", "old text three"])
    bm25_store.index_document("d1", old)
    fake_qdrant.delete_document("d1")
    new = fake_qdrant.put_document("d1", ["fresh content"], prefix="d1v2")
    bm25_store.index_document("d1", new)

    index = bm25_store.get_index()
    assert index.chunk_ids("d1") == ["d1v2-0"]
    assert ids(index) == set(fake_qdrant.points)
    assert bm25_store.search("old", top_k=5) == []


def test_index_document_on_cold_start_matches_qdrant(fake_qdrant, persisted):
    # Qdrant already holds the new document when the hook runs (upsert first).
    fake_qdrant.put_document("d1", ["alpha"])
    chunks = fake_qdrant.put_document("d2", ["beta"])
    assert bm25_store.index_document("d2", chunks) is True
    assert ids(bm25_store.get_index()) == set(fake_qdrant.points)


def test_remove_unknown_document_is_harmless(fake_qdrant):
    fake_qdrant.put_document("d1", ["alpha"])
    assert bm25_store.remove_document("nope") is True
    assert bm25_store.get_index().num_chunks == 1


# ---------------------------------------------- failures and recovery path

def test_sync_failure_never_raises_and_marks_rebuild(fake_qdrant):
    chunks = fake_qdrant.put_document("d1", ["alpha"])
    fake_qdrant.fail = True
    assert bm25_store.index_document("d1", chunks) is False
    assert bm25_store.remove_document("d1") is False
    st = bm25_store.status()
    assert st["needs_rebuild"] is True
    assert "failed" in st["last_error"]


def test_loaded_index_syncs_without_contacting_qdrant(fake_qdrant):
    fake_qdrant.put_document("d1", ["alpha"])
    bm25_store.get_index()
    fake_qdrant.fail = True                          # Qdrant outage after load
    chunks = fake_qdrant.put_document("d2", ["beta"])
    assert bm25_store.index_document("d2", chunks) is True
    assert bm25_store.search("beta", top_k=1)[0]["id"] == "d2-0"


def test_next_sync_after_failure_rebuilds_and_recovers(fake_qdrant, monkeypatch):
    fake_qdrant.put_document("d1", ["alpha"])
    bm25_store.get_index()
    chunks = fake_qdrant.put_document("d2", ["beta"])
    original_add = BM25Index.add_document

    def fail_once(self, *a, **k):
        raise RuntimeError("transient failure")

    monkeypatch.setattr(BM25Index, "add_document", fail_once)
    assert bm25_store.index_document("d2", chunks) is False
    monkeypatch.setattr(BM25Index, "add_document", original_add)

    more = fake_qdrant.put_document("d3", ["gamma"])
    assert bm25_store.index_document("d3", more) is True
    st = bm25_store.status()
    assert st["needs_rebuild"] is False
    assert st["last_rebuild_reason"] == "marked for rebuild after a sync failure"
    assert ids(bm25_store.get_index()) == set(fake_qdrant.points)   # d2 recovered too


def test_unexpected_index_error_marks_rebuild(fake_qdrant, monkeypatch):
    fake_qdrant.put_document("d1", ["alpha"])
    bm25_store.get_index()

    def boom(*a, **k):
        raise RuntimeError("tokenizer exploded")

    monkeypatch.setattr(BM25Index, "add_document", boom)
    assert bm25_store.index_document("d1", []) is False
    assert bm25_store.status()["needs_rebuild"] is True


def test_persist_failure_keeps_memory_index_and_reports(fake_qdrant, persisted, monkeypatch):
    fake_qdrant.put_document("d1", ["alpha"])
    bm25_store.get_index()

    def fail_save(self, path):
        raise OSError("disk full")

    monkeypatch.setattr(BM25Index, "save", fail_save)
    chunks = fake_qdrant.put_document("d2", ["beta"])
    assert bm25_store.index_document("d2", chunks) is True
    st = bm25_store.status()
    assert st["needs_rebuild"] is False             # memory index is still correct
    assert "Persist failed" in st["last_error"]
    assert bm25_store.search("beta", top_k=1)[0]["id"] == "d2-0"


def test_stale_file_after_persist_failure_is_rebuilt_on_restart(fake_qdrant, persisted, monkeypatch):
    fake_qdrant.put_document("d1", ["alpha"])
    bm25_store.get_index()                           # file written with d1
    monkeypatch.setattr(BM25Index, "save", lambda self, path: (_ for _ in ()).throw(OSError("x")))
    bm25_store.index_document("d2", fake_qdrant.put_document("d2", ["beta"]))
    monkeypatch.undo()
    monkeypatch.setattr(bm25_store, "scroll_all_points", fake_qdrant.scroll)

    bm25_store.reset()                               # simulate a backend restart
    index = bm25_store.get_index()
    assert ids(index) == set(fake_qdrant.points)
    assert bm25_store.status()["last_rebuild_reason"].startswith("stale persisted index")


def test_manual_rebuild(fake_qdrant):
    fake_qdrant.put_document("d1", ["alpha"])
    fake_qdrant.fail = True
    bm25_store.index_document("d1", [])
    fake_qdrant.fail = False

    st = bm25_store.rebuild()
    assert st["needs_rebuild"] is False
    assert st["last_error"] is None
    assert st["last_rebuild_reason"] == "manual"
    assert st["num_chunks"] == 1


def test_manual_rebuild_failure_raises(fake_qdrant):
    fake_qdrant.fail = True
    with pytest.raises(bm25_store.BM25StoreError):
        bm25_store.rebuild()
    assert bm25_store.status()["needs_rebuild"] is True


def test_default_index_path_is_under_backend(monkeypatch):
    bm25_store.configure_persistence(enabled=True)
    path = bm25_store.get_index_path()
    assert path.replace("\\", "/").endswith("backend/bm25_index/index.json")
    bm25_store.configure_persistence(enabled=False)
    assert bm25_store.get_index_path() is None


# ------------------------------------------------------------- concurrency

def test_concurrent_sync_and_search_stay_consistent(fake_qdrant):
    fake_qdrant.put_document("base", ["shared term base"])
    bm25_store.get_index()
    docs = {f"doc{i}": fake_qdrant.put_document(f"doc{i}", [f"shared term {i} a", f"shared term {i} b"])
            for i in range(12)}
    errors = []

    def writer(doc_id, chunks):
        try:
            for _ in range(5):
                assert bm25_store.index_document(doc_id, chunks)
                assert bm25_store.remove_document(doc_id)
            assert bm25_store.index_document(doc_id, chunks)
        except Exception as e:   # pragma: no cover - surfaced below
            errors.append(e)

    def reader():
        try:
            for _ in range(50):
                for r in bm25_store.search("shared term", top_k=10):
                    assert r["id"] in fake_qdrant.points
        except Exception as e:   # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=writer, args=item) for item in docs.items()]
    threads += [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    index = bm25_store.get_index()
    assert ids(index) == set(fake_qdrant.points)
    assert index.num_documents == 13
    assert bm25_store.status()["needs_rebuild"] is False


# ----------------------------------- integration: real API + in-memory Qdrant

@pytest.fixture
def real_qdrant(monkeypatch):
    """Fresh, empty in-memory Qdrant for this test only."""
    client = vector_storage.QdrantClient(location=":memory:")  # real class bound before any test patching
    monkeypatch.setattr(vector_storage, "_client", client)
    return client


@pytest.fixture
def api(real_qdrant):
    with patch("app.api.documents.embed_text", new_callable=AsyncMock) as embed, \
         patch("app.api.documents.log_activity"):
        embed.return_value = [0.1, 0.2, 0.3, 0.4]
        yield TestClient(app)


def _ingest(client, name, text):
    response = client.post(
        "/api/documents/ingest",
        files={"file": (name, text.encode("utf-8"), "text/plain")},
        data={"chunk_size": "60", "chunk_overlap": "10"},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _qdrant_state():
    return {pid: payload for pid, payload in vector_storage.scroll_all_points(with_payload=True)}


def _assert_bm25_matches_qdrant():
    qdrant = _qdrant_state()
    index = bm25_store.get_index()
    assert set(index.chunk_ids()) == set(qdrant)
    for pid, payload in qdrant.items():
        chunk = index._chunks[pid]
        assert chunk["text"] == payload["text"]
        assert chunk["metadata"] == {k: v for k, v in payload.items() if k != "text"}
        assert chunk["document_id"] == payload["document_id"]


DOC_A = ("The adjacency matrix A has entries 1 for an edge and 0 otherwise. "
         "BFS explores layer-by-layer using a queue in O(V+E) time.")
DOC_B = ("The Fiedler value is the second smallest eigenvalue of the Laplacian L. "
         "DFS uses a stack or recursion with backtracking.")


def test_api_ingest_indexes_chunks_with_qdrant_ids_and_metadata(api):
    body = _ingest(api, "a.txt", DOC_A)
    assert body["total_chunks"] > 1
    _assert_bm25_matches_qdrant()
    top = bm25_store.search("BFS queue", top_k=1)[0]
    assert top["document_id"] == body["document_id"]
    assert top["metadata"]["filename"] == "a.txt"


def test_api_delete_removes_chunks(api):
    a = _ingest(api, "a.txt", DOC_A)
    b = _ingest(api, "b.txt", DOC_B)
    assert api.delete(f"/api/documents/{a['document_id']}").status_code == 200
    _assert_bm25_matches_qdrant()
    index = bm25_store.get_index()
    assert not index.has_document(a["document_id"])
    assert index.has_document(b["document_id"])
    assert bm25_store.search("adjacency", top_k=5) == []


def test_api_replace_document_leaves_no_stale_chunks(api):
    a = _ingest(api, "a.txt", DOC_A)
    api.delete(f"/api/documents/{a['document_id']}")
    revised = _ingest(api, "a.txt", DOC_A + " Revised: GCN layers aggregate neighbours.")
    _assert_bm25_matches_qdrant()
    index = bm25_store.get_index()
    assert index.document_ids() == [revised["document_id"]]
    assert bm25_store.search("GCN", top_k=1)[0]["document_id"] == revised["document_id"]


def test_api_duplicate_upload_does_not_duplicate_chunks(api):
    _ingest(api, "a.txt", DOC_A)
    before = bm25_store.get_index().num_chunks
    again = _ingest(api, "a.txt", DOC_A)
    assert again["already_indexed"] is True
    assert bm25_store.get_index().num_chunks == before
    _assert_bm25_matches_qdrant()


def test_api_bm25_failure_does_not_block_ingest_or_delete(api, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("bm25 broken")

    monkeypatch.setattr(BM25Index, "add_document", boom)
    monkeypatch.setattr(BM25Index, "remove_document", boom)

    body = _ingest(api, "a.txt", DOC_A)
    assert len(_qdrant_state()) == body["total_chunks"]   # dense ingestion succeeded
    assert bm25_store.status()["needs_rebuild"] is True
    assert api.delete(f"/api/documents/{body['document_id']}").status_code == 200
    assert _qdrant_state() == {}

    monkeypatch.undo()
    monkeypatch.setattr(vector_storage, "_client", vector_storage._client)
    _assert_bm25_matches_qdrant()                         # next access recovers


def test_api_hook_exception_is_contained(api, monkeypatch):
    def explode(*a, **k):
        raise RuntimeError("hook bug")

    monkeypatch.setattr(bm25_store, "index_document", explode)
    monkeypatch.setattr(bm25_store, "remove_document", explode)
    body = _ingest(api, "a.txt", DOC_A)
    assert api.delete(f"/api/documents/{body['document_id']}").status_code == 200


def test_api_status_and_rebuild_endpoints(api):
    _ingest(api, "a.txt", DOC_A)
    status = api.get("/api/retrieval/bm25/status").json()
    assert status["loaded"] is True and status["needs_rebuild"] is False

    rebuilt = api.post("/api/retrieval/bm25/rebuild")
    assert rebuilt.status_code == 200
    assert rebuilt.json()["last_rebuild_reason"] == "manual"
    assert rebuilt.json()["num_chunks"] == len(_qdrant_state())


def test_api_rebuild_endpoint_reports_unavailable(api, monkeypatch):
    def down(*a, **k):
        raise VectorStorageError("qdrant down")

    monkeypatch.setattr(bm25_store, "scroll_all_points", down)
    response = api.post("/api/retrieval/bm25/rebuild")
    assert response.status_code == 503
