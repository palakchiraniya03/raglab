from fastapi import APIRouter, HTTPException, status
from app.schemas import RetrievalRequest, RetrievalResponse, RetrievalResult
from app.services.retrieval import search_chunks, RetrievalError
from app.services.vector_storage import VectorStorageError
from app.services import bm25_store, reranker

router = APIRouter(prefix="/retrieval", tags=["retrieval"])

@router.post("/search", response_model=RetrievalResponse)
async def search_documents(request: RetrievalRequest):
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query cannot be empty")
        
    if request.top_k <= 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="top_k must be a positive integer")
        
    search_kwargs = dict(query=request.query, top_k=request.top_k, document_id=request.document_id)
    if request.strategy is not None:
        search_kwargs["strategy"] = request.strategy
    try:
        results = await search_chunks(**search_kwargs)
    except RetrievalError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Unexpected error: {str(e)}")

    response_results = []
    for res in results:
        response_results.append(
            RetrievalResult(
                text=res["text"],
                score=res["score"],
                semantic_score=res.get("semantic_score"),
                lexical_boost=res.get("lexical_boost"),
                final_score=res.get("final_score"),
                selected=res.get("selected"),
                dense_rank=res.get("dense_rank"),
                bm25_rank=res.get("bm25_rank"),
                bm25_score=res.get("bm25_score"),
                rrf_score=res.get("rrf_score"),
                rerank_score=res.get("rerank_score"),
                rerank_rank=res.get("rerank_rank"),
                hybrid_rank=res.get("hybrid_rank"),
                metadata=res["metadata"]
            )
        )

    from app.config import settings
    return RetrievalResponse(
        query=request.query,
        results=response_results,
        retrieval_strategy=getattr(results, "strategy", request.strategy or settings.RETRIEVAL_STRATEGY),
        retrieval_note=getattr(results, "note", None),
        rerank_latency=getattr(results, "rerank_latency", None),
    )


# BM25 index maintenance. Plain `def` endpoints run in FastAPI's threadpool;
# bm25_store serialises all access with a lock.

@router.get("/bm25/status")
def bm25_index_status():
    return bm25_store.status()


@router.post("/bm25/rebuild")
def bm25_index_rebuild():
    try:
        return bm25_store.rebuild(reason="manual")
    except bm25_store.BM25StoreError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))


@router.get("/rerank/status")
def rerank_status():
    """Reranker state. Never loads the model."""
    return reranker.status()
