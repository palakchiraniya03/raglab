from pydantic import BaseModel
from typing import List, Literal, Optional

class ChunkMetadata(BaseModel):
    document_id: str
    filename: str
    file_type: str
    page: Optional[int]
    chunk_index: int
    char_start: int
    char_end: int

class ChunkResponse(BaseModel):
    text: str
    metadata: ChunkMetadata

class DocumentItem(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int

class IngestResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    total_characters: int
    total_chunks: int
    embedded_chunks: int
    collection: str
    chunks: List[ChunkResponse] = []
    already_indexed: bool = False

class RetrievalRequest(BaseModel):
    query: str
    top_k: int = 5
    document_id: Optional[str] = None
    operation: str = "ask"
    # None = use the configured default (settings.RETRIEVAL_STRATEGY)
    strategy: Optional[Literal["dense", "hybrid", "hybrid_rerank"]] = None

class RetrievalResult(BaseModel):
    text: str
    score: float
    semantic_score: Optional[float] = None
    lexical_boost: Optional[float] = None
    final_score: Optional[float] = None
    selected: Optional[bool] = None
    # Hybrid-only diagnostics (None for dense results)
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    # hybrid_rerank only: cross-encoder score, new rank, and the rank before reranking
    rerank_score: Optional[float] = None
    rerank_rank: Optional[int] = None
    hybrid_rank: Optional[int] = None
    metadata: dict

class RetrievalResponse(BaseModel):
    query: str
    results: List[RetrievalResult]
    retrieval_strategy: Optional[str] = None
    retrieval_note: Optional[str] = None
    rerank_latency: Optional[float] = None  # seconds spent reranking (None = not attempted)

class GenerationRequest(BaseModel):
    prompt: str

class GenerationResponse(BaseModel):
    text: str

class ReproducibilityInfo(BaseModel):
    prompt: str
    model: str
    temperature: float

class GroundingFinding(BaseModel):
    code: str
    severity: Literal["info", "warning", "failure"]
    term: Optional[str] = None
    detail: str

class GroundingInfo(BaseModel):
    """Result of the term-presence grounding checks. It never states that an answer is true."""
    status: Literal["not_checked", "supported", "warning", "rejected"]
    mode: Literal["warn", "enforce"]
    stage: Optional[Literal["pre", "post"]] = None  # stage that decided the status
    findings: List[GroundingFinding] = []
    cited_sources: List[int] = []        # valid [Source N] indices found in the answer
    invalid_citations: List[int] = []    # indices outside the sources that were provided
    abstained: bool = False
    answer_replaced: bool = False
    original_answer: Optional[str] = None  # only set when answer_replaced is True
    latency_ms: Optional[float] = None
    note: str = (
        "Checks term presence in retrieved text only. They do not verify that an answer is true "
        "or entailed by the evidence."
    )

class RAGResponse(BaseModel):
    answer: str
    sources: List[RetrievalResult]
    reproducibility: Optional[ReproducibilityInfo] = None
    # Strategy actually used (may be "dense" if hybrid was requested but BM25 was unavailable)
    retrieval_strategy: Optional[str] = None
    retrieval_note: Optional[str] = None
    retrieval_latency: Optional[float] = None  # seconds spent in retrieval (includes reranking)
    rerank_latency: Optional[float] = None  # seconds of that spent reranking (None = not attempted)
    grounding: Optional[GroundingInfo] = None  # None when GROUNDING_MODE is "off" or not applicable


class ChunkEvalInfo(BaseModel):
    rank: int
    filename: str
    metadata: dict
    is_relevant: bool

class EvaluationCaseResult(BaseModel):
    id: str
    category: str
    question: str
    answerable: bool
    answer: str
    expected_terms: List[str]
    missing_answer_terms: List[str]
    missing_source_terms: List[str]
    sources_count: int
    has_sources: bool
    answer_passed: bool
    sources_passed: bool
    latency: float
    diagnosis: str
    retrieval_hit: Optional[bool] = None
    precision_at_k: Optional[float] = None
    mrr: Optional[float] = None
    reproducibility: Optional[ReproducibilityInfo] = None
    retrieved_chunks_info: Optional[List[ChunkEvalInfo]] = None
    retrieval_strategy: Optional[str] = None
    retrieval_latency: Optional[float] = None  # seconds; `latency` is end-to-end

class EvaluationSummary(BaseModel):
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    retrieval_success_count: int
    answer_term_pass_count: int
    refusal_success_count: int
    average_latency: float
    avg_precision_at_k: float = 0.0
    avg_mrr: float = 0.0
    retrieval_hit_rate: float = 0.0
    retrieval_strategy: Optional[str] = None
    average_retrieval_latency: Optional[float] = None  # `average_latency` is end-to-end

class EvaluationResponse(BaseModel):
    summary: EvaluationSummary
    results: List[EvaluationCaseResult]
