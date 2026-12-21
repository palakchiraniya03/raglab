"""Ingestion hardening: upload size limit, chunk parameter validation, blank chunks
and embedding / indexing failure handling.

Everything external is mocked: no Ollama, no Qdrant and no BM25 index file is used.
"""
import hashlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import documents
from app.config import settings
from app.main import app
from app.services.embeddings import EmbeddingError
from app.services.vector_storage import VectorStorageError

client = TestClient(app)

VECTOR = [0.1] * 8
# 3 chunks of 10 characters with chunk_size=10, chunk_overlap=0
THREE_CHUNKS = b"A" * 10 + b"B" * 10 + b"C" * 10


@pytest.fixture
def mocks(monkeypatch):
    """Replace every external dependency of the ingest endpoint."""
    m = SimpleNamespace(
        get_doc=MagicMock(return_value=None),
        embed=AsyncMock(return_value=VECTOR),
        init=MagicMock(),
        upsert=MagicMock(),
        delete=MagicMock(),
        bm25_index=MagicMock(),
        bm25_remove=MagicMock(),
    )
    monkeypatch.setattr(documents, "get_document_info", m.get_doc)
    monkeypatch.setattr(documents, "embed_text", m.embed)
    monkeypatch.setattr(documents, "init_collection_if_needed", m.init)
    monkeypatch.setattr(documents, "upsert_points", m.upsert)
    monkeypatch.setattr(documents, "delete_document", m.delete)
    monkeypatch.setattr(documents.bm25_store, "index_document", m.bm25_index)
    monkeypatch.setattr(documents.bm25_store, "remove_document", m.bm25_remove)
    monkeypatch.setattr(documents, "log_activity", MagicMock())
    return m


def ingest(content, name="doc.txt", **form):
    return client.post(
        "/api/documents/ingest",
        files={"file": (name, content, "text/plain")},
        data={k: v for k, v in form.items()},
    )


def assert_nothing_written(m):
    m.upsert.assert_not_called()
    m.bm25_index.assert_not_called()


# --------------------------------------------------------------------------- valid uploads

def test_valid_upload_unchanged(mocks):
    content = b"This is a simple test document.\nIt has multiple lines.\n"
    response = ingest(content, chunk_size=15, chunk_overlap=5)

    assert response.status_code == 200
    data = response.json()
    assert data["document_id"] == hashlib.sha256(content).hexdigest()
    assert data["embedded_chunks"] == len(data["chunks"]) > 1
    assert [c["metadata"]["chunk_index"] for c in data["chunks"]] == list(range(len(data["chunks"])))
    mocks.upsert.assert_called_once()
    assert len(mocks.upsert.call_args.args[0]) == len(data["chunks"])
    mocks.bm25_index.assert_called_once()


def test_valid_upload_with_default_chunk_parameters(mocks):
    response = ingest(b"Hello world. " * 10)
    assert response.status_code == 200
    assert response.json()["total_chunks"] == 1


def test_defaults_are_as_specified():
    assert settings.MAX_UPLOAD_BYTES == 25 * 1024 * 1024
    assert settings.MAX_CHUNK_SIZE == 8000


# --------------------------------------------------------------------------- upload size

def test_oversized_upload_returns_413_and_does_nothing(mocks, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 100)
    response = ingest(b"x" * 101)

    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()
    mocks.get_doc.assert_not_called()
    mocks.embed.assert_not_called()
    assert_nothing_written(mocks)


def test_upload_exactly_at_the_limit_is_accepted(mocks, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 100)
    response = ingest(b"x" * 100)
    assert response.status_code == 200


def test_oversized_upload_is_read_in_blocks_and_closed(monkeypatch):
    """The reader stops shortly after the limit instead of loading the whole file."""
    monkeypatch.setattr(documents, "_READ_BLOCK_BYTES", 10)

    class FakeUpload:
        def __init__(self, size):
            self.remaining = size
            self.bytes_read = 0
            self.closed = False

        async def read(self, n=-1):
            assert n > 0, "must read in bounded blocks, never read() everything"
            n = min(n, self.remaining)
            self.remaining -= n
            self.bytes_read += n
            return b"x" * n

        async def close(self):
            self.closed = True

    import asyncio

    upload = FakeUpload(size=1_000_000)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(documents._read_upload_limited(upload, max_bytes=50))

    assert exc.value.status_code == 413
    assert upload.bytes_read <= 50 + 10  # limit plus at most one block
    assert upload.closed


def test_read_failure_returns_500_and_closes_file():
    import asyncio

    class BrokenUpload:
        closed = False

        async def read(self, n=-1):
            raise OSError("disk gone")

        async def close(self):
            self.closed = True

    upload = BrokenUpload()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(documents._read_upload_limited(upload, max_bytes=50))
    assert exc.value.status_code == 500
    assert upload.closed


# --------------------------------------------------------------------------- chunk parameters

@pytest.mark.parametrize(
    "size, overlap, fragment",
    [
        (0, 0, "chunk_size"),
        (-5, 0, "chunk_size"),
        (8001, 0, "chunk_size"),
        (10, 10, "chunk_overlap"),
        (10, 20, "chunk_overlap"),
        (10, -1, "chunk_overlap"),
    ],
)
def test_invalid_chunk_parameters_return_400(mocks, monkeypatch, size, overlap, fragment):
    parse = MagicMock()
    monkeypatch.setattr(documents, "parse_document", parse)

    response = ingest(b"some text", chunk_size=size, chunk_overlap=overlap)

    assert response.status_code == 400
    assert fragment in response.json()["detail"]
    parse.assert_not_called()
    mocks.get_doc.assert_not_called()
    mocks.embed.assert_not_called()
    assert_nothing_written(mocks)


@pytest.mark.parametrize("size, overlap", [(1, 0), (10, 0), (10, 9), (8000, 0), (8000, 7999)])
def test_boundary_chunk_parameters_are_accepted(mocks, size, overlap):
    response = ingest(b"some text to index", chunk_size=size, chunk_overlap=overlap)
    assert response.status_code == 200


@pytest.mark.parametrize("field", ["chunk_size", "chunk_overlap"])
def test_non_integer_chunk_parameter_keeps_fastapi_422(mocks, field):
    response = ingest(b"some text", **{field: "abc"})
    assert response.status_code == 422
    mocks.embed.assert_not_called()


def test_chunker_value_error_is_reported_as_400(mocks, monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("chunker rejected the parameters")

    monkeypatch.setattr(documents, "chunk_text", boom)
    response = ingest(b"some text")
    assert response.status_code == 400
    assert "chunker rejected" in response.json()["detail"]
    assert_nothing_written(mocks)


# --------------------------------------------------------------------------- empty chunks

def test_whitespace_only_chunks_are_skipped_with_contiguous_indices(mocks):
    content = b"A" * 10 + b" " * 10 + b"B" * 10  # middle chunk is blank
    response = ingest(content, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 200
    data = response.json()
    assert [c["text"] for c in data["chunks"]] == ["A" * 10, "B" * 10]
    assert [c["metadata"]["chunk_index"] for c in data["chunks"]] == [0, 1]
    assert data["embedded_chunks"] == 2

    embedded = [call.args[0] for call in mocks.embed.await_args_list]
    assert embedded == ["A" * 10, "B" * 10]
    assert all(t.strip() for t in embedded)
    assert len(mocks.upsert.call_args.args[0]) == 2


def test_blank_chunk_at_the_start_and_end_is_skipped(mocks):
    content = b" " * 10 + b"A" * 10 + b" " * 10
    response = ingest(content, chunk_size=10, chunk_overlap=0)
    assert response.status_code == 200
    assert [c["metadata"]["chunk_index"] for c in response.json()["chunks"]] == [0]


def test_document_with_no_usable_chunks_returns_422(mocks, monkeypatch):
    monkeypatch.setattr(documents, "chunk_text", lambda *a, **k: [("   ", 0, 3), ("\n\n", 3, 5)])
    response = ingest(b"some text")
    assert response.status_code == 422
    assert "No valid text chunks" in response.json()["detail"]
    mocks.embed.assert_not_called()
    assert_nothing_written(mocks)


def test_blank_document_returns_422(mocks):
    response = ingest(b"   \n\n   ")
    assert response.status_code == 422
    mocks.embed.assert_not_called()
    assert_nothing_written(mocks)


# --------------------------------------------------------------------------- embedding failures

@pytest.mark.parametrize("failing_call", [0, 1, 2])
def test_embedding_error_at_any_chunk_writes_nothing(mocks, failing_call):
    effects = [VECTOR, VECTOR, VECTOR]
    effects[failing_call] = EmbeddingError("ollama is down")
    mocks.embed.side_effect = effects

    response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 502
    assert "ollama is down" in response.json()["detail"]
    assert_nothing_written(mocks)
    mocks.delete.assert_not_called()


SECRET = "secret-internal-detail C:\\internal\\path http://10.0.0.5:11434"


@pytest.mark.parametrize("failing_call", [0, 1, 2])
def test_unexpected_embedding_failure_is_a_502_and_writes_nothing(mocks, failing_call, caplog):
    effects = [VECTOR, VECTOR, VECTOR]
    effects[failing_call] = ValueError(SECRET)
    mocks.embed.side_effect = effects

    with caplog.at_level(logging.ERROR, logger=documents.logger.name):
        response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert f"chunk {failing_call}" in detail
    assert assert_no_internal_details(response)
    assert_nothing_written(mocks)


def assert_no_internal_details(response):
    body = response.text
    for leaked in ("secret-internal-detail", "internal", "10.0.0.5", "ValueError", "Traceback"):
        assert leaked not in body, f"{leaked!r} leaked to the client"
    return True


@pytest.mark.parametrize("failing_call", [0, 2])
def test_unexpected_embedding_failure_details_are_logged_server_side(mocks, failing_call, caplog):
    effects = [VECTOR, VECTOR, VECTOR]
    effects[failing_call] = ValueError(SECRET)
    mocks.embed.side_effect = effects

    with caplog.at_level(logging.ERROR, logger=documents.logger.name):
        ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert records, "the failure must be logged"
    assert any(f"chunk {failing_call}" in r.getMessage() for r in records)
    assert any(r.exc_info and "secret-internal-detail" in str(r.exc_info[1]) for r in records)
    assert "Traceback" in caplog.text


def test_embedding_failure_names_the_failing_chunk(mocks):
    mocks.embed.side_effect = [VECTOR, EmbeddingError("timeout"), VECTOR]
    response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)
    assert response.status_code == 502
    assert "chunk 1" in response.json()["detail"]


# --------------------------------------------------------------------------- upsert failure

def test_upsert_failure_cleans_up_and_reports_original_error(mocks):
    mocks.upsert.side_effect = VectorStorageError("qdrant is unavailable")
    content = THREE_CHUNKS

    response = ingest(content, chunk_size=10, chunk_overlap=0)

    document_id = hashlib.sha256(content).hexdigest()
    assert response.status_code == 500
    assert "qdrant is unavailable" in response.json()["detail"]
    mocks.delete.assert_called_once_with(document_id)
    mocks.bm25_remove.assert_called_once_with(document_id)
    mocks.bm25_index.assert_not_called()


def test_duplicate_lookup_failure_then_upsert_failure_does_not_delete_existing_data(mocks, caplog):
    """Ownership unknown: the document may already exist, so nothing may be deleted."""
    mocks.get_doc.side_effect = VectorStorageError("lookup failed")
    mocks.upsert.side_effect = VectorStorageError("qdrant is unavailable")

    with caplog.at_level(logging.WARNING, logger=documents.logger.name):
        response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 500
    assert "qdrant is unavailable" in response.json()["detail"]
    mocks.delete.assert_not_called()
    mocks.bm25_remove.assert_not_called()
    mocks.bm25_index.assert_not_called()
    assert any("skipping cleanup" in r.getMessage() for r in caplog.records)


def test_duplicate_lookup_failure_followed_by_success_still_indexes(mocks):
    mocks.get_doc.side_effect = VectorStorageError("lookup failed")

    response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 200
    mocks.upsert.assert_called_once()
    mocks.delete.assert_not_called()
    mocks.bm25_remove.assert_not_called()


def test_confirmed_new_document_is_cleaned_up_after_upsert_failure(mocks):
    mocks.get_doc.return_value = None  # lookup succeeded and found nothing
    mocks.upsert.side_effect = VectorStorageError("qdrant is unavailable")

    response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    document_id = hashlib.sha256(THREE_CHUNKS).hexdigest()
    assert response.status_code == 500
    mocks.delete.assert_called_once_with(document_id)
    mocks.bm25_remove.assert_called_once_with(document_id)


def test_already_indexed_document_is_never_touched(mocks):
    mocks.get_doc.return_value = {
        "document_id": hashlib.sha256(THREE_CHUNKS).hexdigest(),
        "filename": "doc.txt",
        "file_type": "txt",
        "chunk_count": 3,
    }
    response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 200
    assert response.json()["already_indexed"] is True
    mocks.embed.assert_not_called()
    mocks.upsert.assert_not_called()
    mocks.delete.assert_not_called()
    mocks.bm25_remove.assert_not_called()


def test_cleanup_failure_is_logged_and_does_not_hide_the_upsert_error(mocks, caplog):
    mocks.upsert.side_effect = VectorStorageError("qdrant is unavailable")
    mocks.delete.side_effect = RuntimeError("cleanup exploded")

    with caplog.at_level(logging.ERROR, logger=documents.logger.name):
        response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 500
    assert "qdrant is unavailable" in response.json()["detail"]
    assert "cleanup exploded" not in response.json()["detail"]
    assert any("cleanup exploded" in r.getMessage() for r in caplog.records)
    mocks.bm25_remove.assert_called_once()  # BM25 cleanup is still attempted


def test_bm25_cleanup_failure_does_not_hide_the_upsert_error(mocks):
    mocks.upsert.side_effect = VectorStorageError("qdrant is unavailable")
    mocks.bm25_remove.side_effect = RuntimeError("bm25 exploded")

    response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)

    assert response.status_code == 500
    assert "qdrant is unavailable" in response.json()["detail"]


def test_single_upsert_architecture_is_preserved(mocks):
    response = ingest(THREE_CHUNKS, chunk_size=10, chunk_overlap=0)
    assert response.status_code == 200
    mocks.upsert.assert_called_once()
    assert len(mocks.upsert.call_args.args[0]) == 3
    mocks.delete.assert_not_called()
    mocks.bm25_remove.assert_not_called()


# --------------------------------------------------------------------------- concurrent identical uploads
#
# Drives the real ASGI app with overlapping requests (httpx + ASGITransport) against a
# small stateful fake store, so a request really can run while another one is
# in the middle of embedding.

import asyncio  # noqa: E402

import httpx  # noqa: E402

OTHER_DOC = b"X" * 10 + b"Y" * 10 + b"Z" * 10
THREE_CHUNK_ID = hashlib.sha256(THREE_CHUNKS).hexdigest()
OTHER_DOC_ID = hashlib.sha256(OTHER_DOC).hexdigest()


class FakeStore:
    """Stateful stand-in for Qdrant: a document exists after a successful upsert."""

    def __init__(self):
        self.docs = {}
        self.upsert_calls = 0
        self.fail_upserts = set()  # 1-based upsert call numbers that must fail
        self.deleted = []

    def get_info(self, document_id):
        return self.docs.get(document_id)

    def upsert(self, points):
        self.upsert_calls += 1
        if self.upsert_calls in self.fail_upserts:
            raise VectorStorageError("qdrant is unavailable")
        document_id = points[0].payload["document_id"]
        self.docs[document_id] = {
            "document_id": document_id,
            "filename": "doc.txt",
            "file_type": "txt",
            "chunk_count": len(points),
        }

    def delete(self, document_id):
        self.deleted.append(document_id)
        self.docs.pop(document_id, None)


class SlowEmbedder:
    """Async embedder that lets other requests run while it 'embeds'."""

    def __init__(self, hold=None, fail_with=None):
        self.hold = hold  # asyncio.Event: block every call until set
        self.fail_with = fail_with
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.first_call = asyncio.Event()

    async def __call__(self, text):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.first_call.set()
        try:
            if self.hold is not None:
                await self.hold.wait()
            else:
                await asyncio.sleep(0.02)
            if self.fail_with is not None:
                raise self.fail_with
        finally:
            self.active -= 1
        return VECTOR


@pytest.fixture
def store(monkeypatch):
    s = FakeStore()
    monkeypatch.setattr(documents, "get_document_info", s.get_info)
    monkeypatch.setattr(documents, "upsert_points", s.upsert)
    monkeypatch.setattr(documents, "delete_document", s.delete)
    monkeypatch.setattr(documents, "init_collection_if_needed", MagicMock())
    monkeypatch.setattr(documents.bm25_store, "index_document", MagicMock())
    monkeypatch.setattr(documents.bm25_store, "remove_document", MagicMock())
    monkeypatch.setattr(documents, "log_activity", MagicMock())
    return s


def run_scenario(coro_fn):
    """Run ``coro_fn(http_client)`` on a fresh loop against the real ASGI app."""

    async def runner():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            return await coro_fn(http)

    return asyncio.run(runner())


def post(http, content):
    return http.post(
        "/api/documents/ingest",
        files={"file": ("doc.txt", content, "text/plain")},
        data={"chunk_size": 10, "chunk_overlap": 0},
    )


async def wait_until(condition, timeout=3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


def waiters(document_id):
    entry = documents._document_locks.get(document_id)
    return entry[1] if entry else 0


def test_concurrent_identical_uploads_are_serialized(store, monkeypatch):
    embedder = SlowEmbedder()
    monkeypatch.setattr(documents, "embed_text", embedder)

    async def scenario(http):
        return await asyncio.gather(post(http, THREE_CHUNKS), post(http, THREE_CHUNKS))

    first, second = run_scenario(scenario)

    assert first.status_code == 200 and second.status_code == 200
    assert sorted([first.json()["already_indexed"], second.json()["already_indexed"]]) == [False, True]
    assert store.upsert_calls == 1                 # indexed once
    assert embedder.calls == 3                     # embedded once, not twice
    assert embedder.max_active == 1                # never two ingests of one document at once
    assert store.deleted == []
    assert THREE_CHUNK_ID in store.docs
    assert documents._document_locks == {}


def test_first_upload_fails_second_waits_then_ingests_itself(store, monkeypatch):
    """A fails and cleans up; B (queued behind A) then ingests as a confirmed-new document."""
    store.fail_upserts = {1}
    async def scenario(http):
        hold = asyncio.Event()
        embedder = SlowEmbedder(hold=hold)
        monkeypatch.setattr(documents, "embed_text", embedder)

        task_a = asyncio.create_task(post(http, THREE_CHUNKS))
        await asyncio.wait_for(embedder.first_call.wait(), 3)       # A holds the lock, embedding
        task_b = asyncio.create_task(post(http, THREE_CHUNKS))
        await wait_until(lambda: waiters(THREE_CHUNK_ID) == 2)      # B is queued behind A
        await asyncio.sleep(0.05)                                   # give B every chance to run
        assert embedder.calls == 1 and embedder.max_active == 1     # B has not started embedding
        assert store.upsert_calls == 0

        hold.set()
        return await task_a, await task_b

    resp_a, resp_b = run_scenario(scenario)

    assert resp_a.status_code == 500
    assert "qdrant is unavailable" in resp_a.json()["detail"]
    assert resp_b.status_code == 200 and resp_b.json()["already_indexed"] is False
    assert store.deleted == [THREE_CHUNK_ID]       # only A's failed attempt was cleaned up ...
    assert store.upsert_calls == 2
    assert THREE_CHUNK_ID in store.docs            # ... and B's document is there
    assert documents._document_locks == {}


def test_second_upsert_failure_can_no_longer_delete_the_first_uploads_document(store, monkeypatch):
    """The reported scenario: A succeeds, B would have failed. B must not touch A's document."""
    store.fail_upserts = {2}  # any second upsert would fail
    monkeypatch.setattr(documents, "embed_text", SlowEmbedder())

    async def scenario(http):
        return await asyncio.gather(post(http, THREE_CHUNKS), post(http, THREE_CHUNKS))

    first, second = run_scenario(scenario)

    assert first.status_code == 200 and second.status_code == 200
    assert store.upsert_calls == 1                 # B never attempted the failing upsert
    assert store.deleted == []
    assert THREE_CHUNK_ID in store.docs
    assert documents._document_locks == {}


def test_different_documents_are_still_ingested_in_parallel(store, monkeypatch):
    embedder = SlowEmbedder()
    monkeypatch.setattr(documents, "embed_text", embedder)

    async def scenario(http):
        return await asyncio.gather(post(http, THREE_CHUNKS), post(http, OTHER_DOC))

    first, second = run_scenario(scenario)

    assert first.status_code == 200 and second.status_code == 200
    assert embedder.max_active == 2                # the two documents embedded at the same time
    assert store.upsert_calls == 2
    assert {THREE_CHUNK_ID, OTHER_DOC_ID} == set(store.docs)
    assert documents._document_locks == {}


def test_lock_registry_is_empty_after_every_kind_of_request(store, monkeypatch):
    async def scenario(http):
        results = []
        # success
        monkeypatch.setattr(documents, "embed_text", SlowEmbedder())
        results.append(await post(http, THREE_CHUNKS))
        assert documents._document_locks == {}
        # embedding failure
        monkeypatch.setattr(documents, "embed_text", SlowEmbedder(fail_with=EmbeddingError("down")))
        results.append(await post(http, OTHER_DOC))
        assert documents._document_locks == {}
        # upsert failure
        store.fail_upserts = {store.upsert_calls + 1}
        monkeypatch.setattr(documents, "embed_text", SlowEmbedder())
        results.append(await post(http, b"Q" * 30))
        assert documents._document_locks == {}
        # duplicate
        results.append(await post(http, THREE_CHUNKS))
        return results

    ok, embed_failed, upsert_failed, duplicate = run_scenario(scenario)

    assert [ok.status_code, embed_failed.status_code, upsert_failed.status_code, duplicate.status_code] == [200, 502, 500, 200]
    assert duplicate.json()["already_indexed"] is True
    assert documents._document_locks == {}


def test_cancelled_request_releases_the_lock_and_keeps_registry_consistent(store, monkeypatch):
    async def scenario(http):
        hold = asyncio.Event()
        embedder = SlowEmbedder(hold=hold)
        monkeypatch.setattr(documents, "embed_text", embedder)

        # (a) cancel a request that is HOLDING the lock
        task_a = asyncio.create_task(post(http, THREE_CHUNKS))
        await asyncio.wait_for(embedder.first_call.wait(), 3)
        task_a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_a
        assert documents._document_locks == {}

        # the lock is free again: a new request for the same document goes through
        hold.set()
        again = await asyncio.wait_for(post(http, THREE_CHUNKS), 5)
        assert again.status_code == 200

        # (b) cancel a request that is WAITING for the lock, while the holder keeps going
        hold.clear()
        embedder.first_call.clear()
        holder = asyncio.create_task(post(http, OTHER_DOC))
        await asyncio.wait_for(embedder.first_call.wait(), 3)
        calls_with_holder_only = embedder.calls
        waiter = asyncio.create_task(post(http, OTHER_DOC))
        await wait_until(lambda: waiters(OTHER_DOC_ID) == 2)
        await asyncio.sleep(0.05)
        assert embedder.calls == calls_with_holder_only             # the waiter is really blocked
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert waiters(OTHER_DOC_ID) == 1          # the holder's entry is still registered
        assert OTHER_DOC_ID in documents._document_locks

        hold.set()
        holder_response = await holder
        assert holder_response.status_code == 200
        assert documents._document_locks == {}     # removed only after the last user left
        return True

    assert run_scenario(scenario)
    assert OTHER_DOC_ID in store.docs


def test_lock_entry_survives_while_any_request_uses_it():
    """Direct check of the registry: an entry is never removed while a user remains."""

    async def scenario():
        key = "doc-key"
        async with documents._document_lock(key):
            entry = documents._document_locks[key]
            waiter = asyncio.create_task(_enter(key))
            await wait_until(lambda: waiters(key) == 2)
            assert documents._document_locks[key] is entry
        await asyncio.wait_for(waiter, 3)
        assert key not in documents._document_locks

    async def _enter(key):
        async with documents._document_lock(key):
            return documents._document_locks[key][1]

    asyncio.run(scenario())
