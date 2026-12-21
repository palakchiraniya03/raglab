from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Literal, Optional

class Settings(BaseSettings):
    PROJECT_NAME: str = "RAGLab"
    API_PREFIX: str = "/api"
    CORS_ORIGINS: List[str] = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"]
    
    # Phase 3 Configuration
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    EMBEDDING_MODEL: str = "nomic-embed-text"
    QDRANT_COLLECTION: str = "raglab_documents"

    # Phase 4 Configuration
    GENERATION_MODEL: str = "gemma3:1b"
    OLLAMA_TIMEOUT: float = 120.0
    RETRIEVAL_SCORE_THRESHOLD: float = 0.50
    RAG_MAX_CONTEXT_CHUNKS: int = 3

    # Ingestion limits
    MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024  # largest accepted upload (HTTP 413 above this)
    MAX_CHUNK_SIZE: int = 8000                # largest accepted chunk_size, in characters
    LEXICAL_BOOST_WEIGHT: float = 0.07

    # Retrieval strategy: "dense" (Qdrant vector search, the default) or
    # "hybrid" (dense + BM25 fused with Reciprocal Rank Fusion).
    RETRIEVAL_STRATEGY: str = "dense"
    RRF_K: int = 60
    HYBRID_CANDIDATE_POOL: int = 20  # candidates taken from each retriever before fusion
    # A chunk found only by BM25 (not by dense search) must contain at least this
    # fraction of the question's meaningful words to be fused in.
    HYBRID_MIN_TERM_COVERAGE: float = 0.5

    # Optional cross-encoder reranking ("hybrid_rerank" strategy). The model is
    # loaded lazily on first use; nothing is loaded for dense or hybrid retrieval.
    # Requires the optional package in requirements-rerank.txt; without it the strategy
    # falls back to hybrid with an explanatory note.
    RERANK_MODEL: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    RERANK_CANDIDATES: int = 10      # fused hybrid candidates passed to the reranker
    RERANK_CACHE_DIR: Optional[str] = None  # None = FastEmbed's default cache location
    RERANK_RETRY_SECONDS: float = 60.0      # after a failed load, wait this long before retrying

    # Answer-grounding checks. "off" runs nothing; "warn" reports findings without changing the
    # answer; "enforce" is reserved for a later stage and is not implemented yet.
    GROUNDING_MODE: Literal["off", "warn", "enforce"] = "warn"

    # BM25 lexical index (kept in sync with Qdrant)
    BM25_K1: float = 1.5
    BM25_B: float = 0.75
    BM25_INDEX_PATH: str = "bm25_index/index.json"  # relative to the backend directory

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
