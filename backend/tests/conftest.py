from app.services.vector_storage import configure_test_mode
from app.services import bm25_store

# Configure isolated in-memory Qdrant before tests access vector storage.
configure_test_mode(True)

# Keep the BM25 index in memory only: tests never write to backend/bm25_index.
bm25_store.configure_persistence(enabled=False)
