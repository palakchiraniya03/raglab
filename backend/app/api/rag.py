import hashlib
import logging
import time
from fastapi import APIRouter, HTTPException, status
from app.schemas import RetrievalRequest, RAGResponse, RetrievalResult, ReproducibilityInfo, GroundingInfo
from app.services.retrieval import search_chunks, RetrievalError
from app.services.generation import generate_text, GenerationError
from app.services.activity_log import log_activity
from app.services.grounding_adapter import build_grounding_info

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])

@router.post("/ask", response_model=RAGResponse)
async def ask_question(request: RetrievalRequest):
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query cannot be empty")
        
    if request.top_k <= 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="top_k must be a positive integer")

    # 1. Retrieve chunks (strategy is only passed when explicitly requested)
    search_kwargs = dict(query=request.query, top_k=request.top_k, document_id=request.document_id)
    if request.strategy is not None:
        search_kwargs["strategy"] = request.strategy
    retrieval_start = time.perf_counter()
    try:
        retrieved_chunks = await search_chunks(**search_kwargs)
    except RetrievalError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Retrieval failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Unexpected retrieval error: {str(e)}")
    retrieval_latency = time.perf_counter() - retrieval_start

    from app.config import settings
    retrieval_strategy = getattr(
        retrieved_chunks, "strategy", request.strategy or settings.RETRIEVAL_STRATEGY
    )
    retrieval_note = getattr(retrieved_chunks, "note", None)
    rerank_latency = getattr(retrieved_chunks, "rerank_latency", None)

    # Format sources
    sources = []
    for chunk in retrieved_chunks:
        sources.append(
            RetrievalResult(
                text=chunk["text"],
                score=chunk["score"],
                semantic_score=chunk.get("semantic_score"),
                lexical_boost=chunk.get("lexical_boost"),
                final_score=chunk.get("final_score"),
                selected=chunk.get("selected"),
                dense_rank=chunk.get("dense_rank"),
                bm25_rank=chunk.get("bm25_rank"),
                bm25_score=chunk.get("bm25_score"),
                rrf_score=chunk.get("rrf_score"),
                rerank_score=chunk.get("rerank_score"),
                rerank_rank=chunk.get("rerank_rank"),
                hybrid_rank=chunk.get("hybrid_rank"),
                metadata=chunk["metadata"]
            )
        )

    # Limit context chunks
    sources = sources[:settings.RAG_MAX_CONTEXT_CHUNKS]

    # Attach retrieved sources to request object if a sink is provided (used by evaluation across timeouts)
    if hasattr(request, "_sources_sink") and request._sources_sink is not None:
        request._sources_sink.extend(sources)

    # 2. Check if context is found
    if not sources:
        return RAGResponse(
            answer="I'm sorry, but I could not find any relevant information in the provided documents to answer your question.",
            sources=[],
            retrieval_strategy=retrieval_strategy,
            retrieval_note=retrieval_note,
            retrieval_latency=retrieval_latency,
            rerank_latency=rerank_latency,
        )

    # 3. Build context string
    context_parts = []
    for i, source in enumerate(sources, 1):
        filename = source.metadata.get("filename", "Unknown")
        page = source.metadata.get("page")
        page_str = f"\nPage: {page}" if page is not None else ""
        context_parts.append(
            f"[Source {i}]\nFilename: {filename}{page_str}\nContent:\n{source.text}\n"
        )
    
    context_string = "\n".join(context_parts)

    # 4. Build prompt
    if request.operation == "compare":
        prompt = f"""
    Compare the information from the provided document context.

    Context:
    {context_string}

    Topic to compare:
    {request.query}

    Instructions:
    - Use the context as the source of truth.
    - Explicitly compare information from the different source documents.
    - Highlight important similarities and differences when the context supports them.
    - Identify which source document supports each important point.
    - When answering, you MUST cite the specific sources using the format [Source N] at the end of each relevant sentence or claim. For example: "The matrix is diagonal [Source 1]." Do not hallucinate citations.
    - Do not use outside knowledge or invent information.
    - If the provided context does not contain enough information for a meaningful comparison, clearly state that.
    - Keep the answer concise.

    Answer:
    """
    else:
        prompt = f"""
    Answer the user's question using the provided document context.

    Context:
    {context_string}

    Question:
    {request.query}

    Instructions:
    - Use the context as the source of truth.
    - Synthesize information from multiple sources if the question requires it.
    - When answering, you MUST cite the specific sources used to support your claims using the format [Source N] at the end of each relevant sentence. For example: "The matrix is diagonal [Source 1]." Do not hallucinate citations.
    - For conceptual/definition questions, answer with the conceptual definition from the document, not an implementation function or code snippet.
    - If the context contains both a prose definition and implementation code, prefer the prose definition unless explicitly asked for code.
    - Include the important defining details explicitly stated in the context, such as formulas/values (e.g., 1 and 0), named terminology (e.g., Fiedler Value), minimum/maximum conditions, and relevant start/target concepts.
    - Do not merely copy a function name as the answer to a conceptual question.
    - Do not use outside knowledge or invent details.
    - If the context genuinely does not contain enough information to answer the question, clearly state that the answer is not available in the provided documents.
    - Keep the answer concise, preferably 1-2 sentences.

    Answer:
    """

    # 5. Generate answer
    try:
        answer = await generate_text(prompt=prompt)
    except GenerationError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Generation failed: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Unexpected generation error: {str(e)}")

    # 5b. Grounding (term-presence checks; never changes the answer, fails open).
    # Applies to the "ask" prompt only. The premise check sees every retrieved chunk (before the
    # context limit), the answer check only the chunks shown to the model, in prompt order.
    grounding = None
    grounding_mode = getattr(settings, "GROUNDING_MODE", "off")
    if request.operation != "compare" and grounding_mode != "off":
        try:
            grounding = build_grounding_info(grounding_mode, request.query, retrieved_chunks, sources, answer)
        except Exception:
            logger.warning("Grounding could not be run; continuing without it.", exc_info=True)
    if not isinstance(grounding, GroundingInfo):
        grounding = None  # anything but a real result (including None) is ignored

    # 6. Return response
    prompt_hash = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    
    activity_details = {
        "query": request.query,
        "top_k": request.top_k,
        "retrieval_strategy": retrieval_strategy,
        "selected_source_count": len(sources),
        "answer_generated": True,
        "prompt_hash": prompt_hash
    }
    if grounding is not None:
        activity_details["grounding_mode"] = grounding.mode
        activity_details["grounding_status"] = grounding.status
        activity_details["grounding_stage"] = grounding.stage

    try:
        log_activity(
            event_type="QUERY",
            document_id=None,
            details=activity_details
        )
    except Exception as e:
        print(f"Audit log failed: {e}")

    reproducibility = ReproducibilityInfo(
        prompt=prompt,
        model=settings.GENERATION_MODEL,
        temperature=0.0
    )
        
    return RAGResponse(
        answer=answer,
        sources=sources,
        reproducibility=reproducibility,
        retrieval_strategy=retrieval_strategy,
        retrieval_note=retrieval_note,
        retrieval_latency=retrieval_latency,
        rerank_latency=rerank_latency,
        grounding=grounding,
    )
