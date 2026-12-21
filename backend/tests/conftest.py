from app.services.vector_storage import configure_test_mode
from app.services import bm25_store

# Configure isolated in-memory Qdrant before tests access vector storage.
configure_test_mode(True)

# Keep the BM25 index in memory only: tests never write to backend/bm25_index.
bm25_store.configure_persistence(enabled=False)


import pytest  # noqa: E402
from app.services import reranker  # noqa: E402


@pytest.fixture(autouse=True)
def _no_real_reranker(monkeypatch):
    """The test suite must never download or load the real cross-encoder.

    Tests that exercise reranking patch ``reranker._load_model`` (or
    ``reranker.rerank``) themselves; anything else that reaches the loader fails
    loudly instead of silently pulling in a model.
    """
    def forbidden(*args, **kwargs):
        raise AssertionError("tests must not load the real reranker model")

    monkeypatch.setattr(reranker, "_load_model", forbidden)
    reranker.reset()
    yield
    reranker.reset()
