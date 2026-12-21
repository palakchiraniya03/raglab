from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List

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
    LEXICAL_BOOST_WEIGHT: float = 0.07

    # Retrieval strategy: "dense" (Qdrant vector search, the default) or
    # "hybrid" (dense + BM25 fused with Reciprocal Rank Fusion).
    RETRIEVAL_STRATEGY: str = "dense"
    RRF_K: int = 60
    HYBRID_CANDIDATE_POOL: int = 20  # candidates taken from each retriever before fusion
    # A chunk found only by BM25 (not by dense search) must contain at least this
    # fraction of the question's meaningful words to be fused in.
    HYBRID_MIN_TERM_COVERAGE: float = 0.5

    # BM25 lexical index (kept in sync with Qdrant)
    BM25_K1: float = 1.5
    BM25_B: float = 0.75
    BM25_INDEX_PATH: str = "bm25_index/index.json"  # relative to the backend directory

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
