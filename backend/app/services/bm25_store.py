"""Process-wide BM25 index kept in sync with Qdrant.

Qdrant is the source of truth for chunks. This module owns one shared
:class:`BM25Index` and keeps it consistent with Qdrant:

* **Lazy load**: the index is created on first use, not at import or startup.
* **Validation**: a persisted index is used only if its chunk ids exactly match
  the point ids in Qdrant. If the file is missing, invalid or stale, the index is
  rebuilt from Qdrant once and persisted again.
* **Incremental sync**: ``index_document`` and ``remove_document`` are called
  after successful Qdrant writes. They never raise: on failure they log, record
  the error and mark the index for rebuild, which happens on the next sync or on
  an explicit :func:`rebuild` (exposed via ``POST /api/retrieval/bm25/rebuild``).
* **Locking**: every read, mutation, rebuild and save holds one re-entrant lock,
  so concurrent requests (including threadpool endpoints) see a consistent index.

Dense retrieval does not depend on this module; a BM25 failure never blocks
ingestion or deletion.
"""
import logging
import os
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional

from app.config import settings
from app.services.bm25 import BM25Index, BM25IndexError
from app.services.vector_storage import scroll_all_points

logger = logging.getLogger("raglab.bm25")

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class BM25StoreError(Exception):
    """Raised when the BM25 index cannot be loaded, validated or rebuilt."""


_lock = threading.RLock()
_index: Optional[BM25Index] = None
_needs_rebuild = False
_persist_enabled = True
_path_override: Optional[str] = None
_last_error: Optional[str] = None
_last_rebuild_at: Optional[float] = None
_last_rebuild_reason: Optional[str] = None


# --------------------------------------------------------------- configuration

def configure_persistence(enabled: bool = True, path: Optional[str] = None) -> None:
    """Enable/disable JSON persistence and optionally override the file path.

    Tests disable persistence so nothing is written to the real backend folder.
    Resets in-memory state so the next access reloads under the new settings.
    """
    global _persist_enabled, _path_override
    with _lock:
        _persist_enabled = enabled
        _path_override = path
        _reset_locked()


def reset() -> None:
    """Drop the in-memory index and status (used by tests)."""
    with _lock:
        _reset_locked()


def _reset_locked() -> None:
    global _index, _needs_rebuild, _last_error, _last_rebuild_at, _last_rebuild_reason
    _index = None
    _needs_rebuild = False
    _last_error = None
    _last_rebuild_at = None
    _last_rebuild_reason = None


def get_index_path() -> Optional[str]:
    """Absolute path of the persisted index, or ``None`` if persistence is off."""
    if not _persist_enabled:
        return None
    path = _path_override or settings.BM25_INDEX_PATH
    return path if os.path.isabs(path) else os.path.join(_BACKEND_DIR, path)


def _new_index() -> BM25Index:
    return BM25Index(k1=settings.BM25_K1, b=settings.BM25_B)


# ------------------------------------------------------------ load / rebuild

def _qdrant_chunk_ids() -> set:
    return {point_id for point_id, _ in scroll_all_points(with_payload=False)}


def _ensure_index_locked() -> BM25Index:
    """Return a validated index, loading or rebuilding as needed. Caller holds the lock."""
    if _index is not None and not _needs_rebuild:
        return _index

    if _needs_rebuild:
        return _rebuild_locked("marked for rebuild after a sync failure")

    path = get_index_path()
    if path is None:
        return _rebuild_locked("persistence disabled")
    if not os.path.exists(path):
        return _rebuild_locked("no persisted index")

    try:
        loaded = BM25Index.load(path, k1=settings.BM25_K1, b=settings.BM25_B)
    except BM25IndexError as e:
        logger.warning("BM25 index at %s is invalid (%s); rebuilding from Qdrant.", path, e)
        return _rebuild_locked(f"invalid persisted index: {e}")

    try:
        qdrant_ids = _qdrant_chunk_ids()
    except Exception as e:
        raise BM25StoreError(f"Cannot validate BM25 index against Qdrant: {e}") from e

    index_ids = set(loaded.chunk_ids())
    if index_ids != qdrant_ids:
        missing = len(qdrant_ids - index_ids)
        extra = len(index_ids - qdrant_ids)
        logger.warning(
            "BM25 index is stale (%d chunks missing, %d extra vs Qdrant); rebuilding.",
            missing, extra,
        )
        return _rebuild_locked(f"stale persisted index ({missing} missing, {extra} extra)")

    _set_index_locked(loaded)
    logger.info("Loaded BM25 index from %s (%d chunks).", path, loaded.num_chunks)
    return loaded


def _set_index_locked(index: BM25Index) -> None:
    global _index, _needs_rebuild
    _index = index
    _needs_rebuild = False


def _rebuild_locked(reason: str) -> BM25Index:
    """Rebuild the index from every chunk in Qdrant, then persist. Caller holds the lock."""
    global _needs_rebuild, _last_error, _last_rebuild_at, _last_rebuild_reason
    try:
        points = scroll_all_points(with_payload=True)
    except Exception as e:
        _needs_rebuild = True
        _last_error = f"Rebuild failed: {e}"
        raise BM25StoreError(f"Cannot rebuild BM25 index from Qdrant: {e}") from e

    by_document: Dict[str, List[Dict[str, Any]]] = {}
    skipped = 0
    for point_id, payload in points:
        document_id = payload.get("document_id")
        if not document_id:
            skipped += 1
            continue
        by_document.setdefault(document_id, []).append({
            "id": point_id,
            "text": payload.get("text", ""),
            "metadata": {k: v for k, v in payload.items() if k != "text"},
        })
    if skipped:
        logger.warning("BM25 rebuild skipped %d Qdrant points without a document_id.", skipped)

    index = _new_index()
    for document_id in sorted(by_document):
        index.add_document(document_id, by_document[document_id])

    _set_index_locked(index)
    _last_rebuild_at = time.time()
    _last_rebuild_reason = reason
    logger.info(
        "Rebuilt BM25 index from Qdrant (%s): %d documents, %d chunks.",
        reason, index.num_documents, index.num_chunks,
    )
    _persist_locked()
    return index


def _persist_locked() -> bool:
    """Save the index. A failure is logged, not raised: the in-memory index stays
    correct and a stale file is detected and rebuilt on the next startup."""
    global _last_error
    path = get_index_path()
    if path is None or _index is None:
        return True
    try:
        _index.save(path)
        return True
    except Exception as e:
        _last_error = f"Persist failed: {e}"
        logger.error("Failed to persist BM25 index to %s: %s", path, e)
        return False


# ------------------------------------------------------------------ public API

def get_index() -> BM25Index:
    """Return the validated shared index (loading or rebuilding if needed).

    Callers must not mutate the returned index or read it concurrently with
    writes; use :func:`search` for lock-protected reads.
    Raises :class:`BM25StoreError` if it cannot be loaded or rebuilt.
    """
    with _lock:
        return _ensure_index_locked()


def search(query: str, top_k: int, document_id: Optional[str] = None,
           min_score: float = 0.0,
           required_terms: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Lock-protected BM25 search. Raises :class:`BM25StoreError` if unavailable."""
    with _lock:
        return _ensure_index_locked().search(
            query, top_k=top_k, document_id=document_id, min_score=min_score,
            required_terms=required_terms,
        )


def index_document(document_id: str, chunks: Iterable[Mapping[str, Any]]) -> bool:
    """Add or replace a document's chunks after a successful Qdrant upsert.

    Never raises. Returns ``True`` if the in-memory index was updated (even if
    saving to disk failed), ``False`` if the index was marked for rebuild.
    """
    global _needs_rebuild, _last_error
    chunk_list = list(chunks)
    with _lock:
        try:
            index = _ensure_index_locked()
            index.add_document(document_id, chunk_list)
            _persist_locked()
            return True
        except Exception as e:
            _needs_rebuild = True
            _last_error = f"index_document({document_id}) failed: {e}"
            logger.error(
                "BM25 sync failed while indexing document %s: %s. "
                "Index marked for rebuild; dense retrieval is unaffected.",
                document_id, e,
            )
            return False


def remove_document(document_id: str) -> bool:
    """Remove a document's chunks after a successful Qdrant delete. Never raises."""
    global _needs_rebuild, _last_error
    with _lock:
        try:
            index = _ensure_index_locked()
            index.remove_document(document_id)
            _persist_locked()
            return True
        except Exception as e:
            _needs_rebuild = True
            _last_error = f"remove_document({document_id}) failed: {e}"
            logger.error(
                "BM25 sync failed while removing document %s: %s. "
                "Index marked for rebuild; dense retrieval is unaffected.",
                document_id, e,
            )
            return False


def rebuild(reason: str = "manual") -> Dict[str, Any]:
    """Force a full rebuild from Qdrant. Raises :class:`BM25StoreError` on failure."""
    global _last_error
    with _lock:
        _last_error = None   # a persist failure during this rebuild will set it again
        _rebuild_locked(reason)
        return status()


def status() -> Dict[str, Any]:
    """Snapshot of the store state. Does not trigger loading."""
    with _lock:
        return {
            "loaded": _index is not None,
            "needs_rebuild": _needs_rebuild,
            "num_documents": _index.num_documents if _index is not None else 0,
            "num_chunks": _index.num_chunks if _index is not None else 0,
            "persistence_enabled": _persist_enabled,
            "index_path": get_index_path(),
            "last_error": _last_error,
            "last_rebuild_at": _last_rebuild_at,
            "last_rebuild_reason": _last_rebuild_reason,
        }
