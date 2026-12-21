from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
import asyncio
import contextlib
import hashlib
import logging
import os
from typing import Optional

from app.schemas import IngestResponse, ChunkResponse, ChunkMetadata, DocumentItem
from app.services.parsing import parse_document, DocumentParsingError
from app.services.chunking import chunk_text
from app.services.embeddings import embed_text, EmbeddingError
from app.services.vector_storage import init_collection_if_needed, upsert_points, VectorStorageError, get_all_documents, get_document_info, delete_document
from app.services.activity_log import log_activity
from app.services import bm25_store
from qdrant_client.http.models import PointStruct
from app.config import settings

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger(__name__)

_READ_BLOCK_BYTES = 1024 * 1024


def _sync_bm25(operation, *args) -> None:
    """Run a BM25 sync hook; never let it affect the dense ingestion/deletion result."""
    try:
        operation(*args)
    except Exception as e:  # bm25_store hooks already catch errors; this is a last guard
        print(f"BM25 sync failed (dense index unaffected): {e}")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Reject chunking parameters that cannot produce sensible chunks (HTTP 400)."""
    max_size = settings.MAX_CHUNK_SIZE
    if chunk_size < 1 or chunk_size > max_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"chunk_size must be between 1 and {max_size} characters (got {chunk_size})",
        )
    if chunk_overlap < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"chunk_overlap must be 0 or greater (got {chunk_overlap})",
        )
    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})",
        )


async def _read_upload_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in blocks, stopping as soon as it exceeds ``max_bytes``.

    An oversized upload is never held in memory beyond one block past the limit.
    Raises HTTP 413 when the limit is exceeded and HTTP 500 if the file cannot be read.
    """
    buffer = bytearray()
    try:
        while True:
            block = await file.read(_READ_BLOCK_BYTES)
            if not block:
                break
            buffer.extend(block)
            if len(buffer) > max_bytes:
                break
    except Exception:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to read file")
    finally:
        try:
            await file.close()
        except Exception:
            pass

    if len(buffer) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File is too large. The maximum upload size is {max_bytes} bytes "
                   f"({max_bytes / (1024 * 1024):.0f} MB).",
        )
    return bytes(buffer)


# Per-document locks. Embedding takes seconds, during which other requests run, so two
# uploads of the same new document could otherwise both pass the duplicate lookup, and
# the failing one's cleanup could delete the copy the other one wrote. The lock is
# per process, which is sufficient here: embedded Qdrant holds an exclusive lock on its
# data folder and the BM25 index lives in process memory, so one process is the only
# supported deployment. Each entry is [lock, number of requests waiting for or holding it].
_document_locks: dict = {}


@contextlib.asynccontextmanager
async def _document_lock(document_id: str):
    """Serialize ingestion of one document id; different documents stay parallel.

    The request registers itself in the registry *before* its first ``await``, and
    deregisters in ``finally`` (which also runs on cancellation). An entry is removed
    only when no request is waiting for or holding it, so a lock in use can never be
    dropped and recreated underneath a waiter. asyncio runs one task at a time, and
    there is no ``await`` between the registry reads and writes, so the counting needs
    no further locking.
    """
    entry = _document_locks.get(document_id)
    if entry is None:
        entry = _document_locks[document_id] = [asyncio.Lock(), 0]
    entry[1] += 1
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if entry[1] == 0 and _document_locks.get(document_id) is entry:
            del _document_locks[document_id]


def _cleanup_failed_ingest(document_id: str) -> None:
    """Best-effort removal of what a failed ingest of ``document_id`` may have written.

    Only call this when this request owns the document, i.e. the duplicate lookup
    confirmed that it was not indexed before the request started; otherwise the
    delete could remove a valid, previously indexed copy.
    Failures are logged and never replace the original error.
    """
    try:
        delete_document(document_id)
    except Exception as e:
        logger.error("Cleanup of dense index for document %s failed: %s", document_id, e)
    _sync_bm25(bm25_store.remove_document, document_id)

@router.get("", response_model=list[DocumentItem])
@router.get("/", response_model=list[DocumentItem], include_in_schema=False)
async def list_documents():
    try:
        return get_all_documents()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(150)
):
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No filename provided")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type. Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    _validate_chunk_params(chunk_size, chunk_overlap)

    content = await _read_upload_limited(file, settings.MAX_UPLOAD_BYTES)

    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File is empty")

    # Generate stable document_id using SHA-256 hash of file content
    document_id = hashlib.sha256(content).hexdigest()

    async with _document_lock(document_id):
        return await _ingest_content(file, ext, content, document_id, chunk_size, chunk_overlap)


async def _ingest_content(
    file: UploadFile,
    ext: str,
    content: bytes,
    document_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> IngestResponse:
    """Index one document. Runs while holding the lock for ``document_id``."""
    # Check if already indexed. ``confirmed_new`` becomes True only when the lookup
    # succeeded and found nothing: only then does this request own whatever it writes,
    # and only then may a failed ingest clean up after itself.
    confirmed_new = False
    try:
        existing_doc = get_document_info(document_id)
        if existing_doc:
            try:
                log_activity(
                    event_type="DUPLICATE",
                    document_id=existing_doc["document_id"],
                    details={
                        "filename": existing_doc["filename"],
                        "file_type": existing_doc["file_type"],
                        "chunk_count": existing_doc["chunk_count"]
                    }
                )
            except Exception as e:
                print(f"Audit log failed: {e}")
                
            return IngestResponse(
                document_id=existing_doc["document_id"],
                filename=existing_doc["filename"],
                file_type=existing_doc["file_type"],
                total_characters=0,
                total_chunks=existing_doc["chunk_count"],
                embedded_chunks=existing_doc["chunk_count"],
                collection=settings.QDRANT_COLLECTION,
                chunks=[],
                already_indexed=True
            )
        confirmed_new = True
    except VectorStorageError:
        pass  # proceed if checking fails; ownership of the document is then unknown

    # Parse document
    try:
        parsed_pages = parse_document(content, ext[1:])  # remove the dot
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except DocumentParsingError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

    if not parsed_pages:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No text could be extracted from the document")

    # Chunking
    chunks_response = []
    global_chunk_index = 0
    total_characters = 0

    for page in parsed_pages:
        page_text = page.text
        if not page_text.strip():
            continue

        try:
            page_chunks = chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        except ValueError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

        for text, start, end in page_chunks:
            if not text.strip():
                continue  # nothing to embed; skipped before an index is assigned
            chunks_response.append(
                ChunkResponse(
                    text=text,
                    metadata=ChunkMetadata(
                        document_id=document_id,
                        filename=file.filename,
                        file_type=ext[1:],
                        page=page.page_num,
                        chunk_index=global_chunk_index,
                        char_start=start,
                        char_end=end
                    )
                )
            )
            global_chunk_index += 1

        total_characters += len(page_text)

    if not chunks_response:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No valid text chunks could be generated")

    # Phase 3: Embed and Store in Qdrant
    import uuid

    points_to_upsert = []

    # Try embedding the first chunk to determine dimension
    try:
        first_embedding = await embed_text(chunks_response[0].text)
        dimension = len(first_embedding)
    except EmbeddingError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e))
    except Exception:
        logger.exception("Unexpected embedding failure at chunk %s", chunks_response[0].metadata.chunk_index)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Embedding failed at chunk {chunks_response[0].metadata.chunk_index} (unexpected error; see server logs).",
        )

    # Initialize collection based on detected dimension
    try:
        init_collection_if_needed(dimension)
    except VectorStorageError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    # Prepare point for first chunk
    payload_dict = chunks_response[0].metadata.model_dump()
    payload_dict["text"] = chunks_response[0].text

    # Deterministic point ID: SHA-256 of document_id + ":" + chunk_index
    # We take the first 32 hex chars to form a valid UUID-like hex string for Qdrant,
    # Qdrant accepts UUID or unsigned integer. We can hash to a UUID string.
    def get_point_id(doc_id: str, c_index: int) -> str:
        hash_str = hashlib.sha256(f"{doc_id}:{c_index}".encode()).hexdigest()
        # Format as UUID: 8-4-4-4-12
        return f"{hash_str[:8]}-{hash_str[8:12]}-{hash_str[12:16]}-{hash_str[16:20]}-{hash_str[20:32]}"

    points_to_upsert.append(
        PointStruct(
            id=get_point_id(document_id, chunks_response[0].metadata.chunk_index),
            vector=first_embedding,
            payload=payload_dict
        )
    )

    # Embed and prepare remaining chunks
    for cr in chunks_response[1:]:
        try:
            vec = await embed_text(cr.text)
        except EmbeddingError as e:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Embedding failed at chunk {cr.metadata.chunk_index}: {str(e)}")
        except Exception:
            logger.exception("Unexpected embedding failure at chunk %s", cr.metadata.chunk_index)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Embedding failed at chunk {cr.metadata.chunk_index} (unexpected error; see server logs).",
            )

        payload_dict = cr.metadata.model_dump()
        payload_dict["text"] = cr.text

        points_to_upsert.append(
            PointStruct(
                id=get_point_id(document_id, cr.metadata.chunk_index),
                vector=vec,
                payload=payload_dict
            )
        )

    # Upsert all points to Qdrant
    try:
        upsert_points(points_to_upsert)
    except VectorStorageError as e:
        if confirmed_new:
            _cleanup_failed_ingest(document_id)
        else:
            logger.warning(
                "Upsert failed for document %s, but its prior existence could not be established; "
                "skipping cleanup so an existing document is not deleted.",
                document_id,
            )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

    # Keep the BM25 lexical index in sync with Qdrant. Chunk ids are the Qdrant
    # point ids and metadata mirrors the Qdrant payload (minus text). Failures are
    # logged and never affect dense ingestion.
    _sync_bm25(
        bm25_store.index_document,
        document_id,
        [
            {
                "id": get_point_id(document_id, cr.metadata.chunk_index),
                "text": cr.text,
                "metadata": cr.metadata.model_dump(),
            }
            for cr in chunks_response
        ],
    )

    try:
        log_activity(
            event_type="INDEX",
            document_id=document_id,
            details={
                "filename": file.filename,
                "file_type": ext[1:],
                "chunk_count": len(chunks_response)
            }
        )
    except Exception as e:
        print(f"Audit log failed: {e}")

    return IngestResponse(
        document_id=document_id,
        filename=file.filename,
        file_type=ext[1:],
        total_characters=total_characters,
        total_chunks=len(chunks_response),
        embedded_chunks=len(points_to_upsert),
        collection=settings.QDRANT_COLLECTION,
        chunks=chunks_response
    )

@router.delete("/{document_id}")
async def delete_indexed_document(document_id: str):
    try:
        existing_doc = get_document_info(document_id)
        if not existing_doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

        delete_document(document_id)
        _sync_bm25(bm25_store.remove_document, document_id)

        try:
            log_activity(
                event_type="DELETE",
                document_id=document_id,
                details={
                    "filename": existing_doc["filename"],
                    "file_type": existing_doc["file_type"],
                    "deleted_chunk_count": existing_doc["chunk_count"]
                }
            )
        except Exception as e:
            print(f"Audit log failed: {e}")

        return {
            "document_id": document_id,
            "deleted": True,
            "deleted_chunk_count": existing_doc["chunk_count"]
        }
    except VectorStorageError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

from app.services.vector_storage import get_document_chunks

@router.get("/{document_id}/chunks", response_model=list[ChunkResponse])
async def list_document_chunks(document_id: str):
    try:
        existing_doc = get_document_info(document_id)
        if not existing_doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
            
        chunks = get_document_chunks(document_id)
        
        response_chunks = []
        for chunk in chunks:
            # Reconstruct ChunkMetadata from payload
            metadata = ChunkMetadata(
                document_id=chunk.get("document_id", ""),
                filename=chunk.get("filename", ""),
                file_type=chunk.get("file_type", ""),
                page=chunk.get("page"),
                chunk_index=chunk.get("chunk_index", 0),
                char_start=chunk.get("char_start", 0),
                char_end=chunk.get("char_end", 0)
            )
            response_chunks.append(ChunkResponse(
                text=chunk.get("text", ""),
                metadata=metadata
            ))
            
        return response_chunks
    except VectorStorageError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
