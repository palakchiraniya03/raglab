"""Optional cross-encoder reranking (FastEmbed, ONNX, CPU only, no network after the first download).

Used only by the "hybrid_rerank" retrieval strategy. Nothing here runs at import
time: the cross-encoder module (``fastembed.rerank.cross_encoder``) is imported and
the model is loaded the first time :func:`rerank` is called with at least one
passage, so the dense and plain hybrid strategies never load the model or the
cross-encoder module. (When FastEmbed is installed, ``qdrant-client`` itself imports
the base ``fastembed`` package at startup; that happens outside this module and
loads no model.)

A failed load is remembered for ``settings.RERANK_RETRY_SECONDS`` so that a
missing package or an offline first run does not retry a download on every
request. Every failure surfaces as :class:`RerankerError`; the caller decides how
to degrade (the retrieval layer falls back to plain hybrid and says so).
"""
import importlib.util
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from app.config import settings

logger = logging.getLogger("raglab.reranker")


class RerankerError(Exception):
    pass


_state_lock = threading.RLock()   # guards loading and the state below
_infer_lock = threading.Lock()    # one inference at a time: ONNX already uses every core

_model: Any = None
_model_name: Optional[str] = None
_load_seconds: Optional[float] = None
_last_error: Optional[str] = None
_failed_at: Optional[float] = None


def _load_model(model_name: str, cache_dir: Optional[str]):
    """Create the cross-encoder. The only place ``fastembed`` is imported (tests patch this)."""
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    kwargs = {"cache_dir": cache_dir} if cache_dir else {}
    return TextCrossEncoder(model_name, **kwargs)


def _describe_load_error(e: BaseException) -> str:
    """Human-readable reason a model could not be loaded (the optional package may be absent)."""
    if isinstance(e, ImportError) and (getattr(e, "name", None) or "").split(".")[0] == "fastembed":
        return "FastEmbed is not installed; enable reranking with 'pip install -r requirements-rerank.txt'"
    return f"Reranker model could not be loaded ({type(e).__name__}: {e})"


def _get_model():
    global _model, _model_name, _load_seconds, _last_error, _failed_at
    with _state_lock:
        if _model is not None:
            return _model

        if _failed_at is not None:
            remaining = settings.RERANK_RETRY_SECONDS - (time.monotonic() - _failed_at)
            if remaining > 0:
                raise RerankerError(f"{_last_error} (not retrying for another {remaining:.0f}s)")

        start = time.perf_counter()
        try:
            model = _load_model(settings.RERANK_MODEL, settings.RERANK_CACHE_DIR)
        except Exception as e:  # ImportError, download/offline errors, corrupt cache, ...
            _last_error = _describe_load_error(e)
            _failed_at = time.monotonic()
            logger.warning(_last_error)
            raise RerankerError(_last_error) from e

        _model, _model_name = model, settings.RERANK_MODEL
        _load_seconds = time.perf_counter() - start
        _last_error, _failed_at = None, None
        logger.info("Loaded reranker %s in %.1fs", _model_name, _load_seconds)
        return _model


def rerank(query: str, passages: List[str]) -> List[float]:
    """Relevance score per passage, in input order (higher = more relevant).

    An empty passage list returns ``[]`` without loading the model.
    """
    if not passages:
        return []

    model = _get_model()
    try:
        with _infer_lock:
            scores = [float(s) for s in model.rerank(query, passages)]
    except Exception as e:
        raise RerankerError(f"Reranking failed ({type(e).__name__}: {e})") from e

    if len(scores) != len(passages):
        raise RerankerError(f"Reranker returned {len(scores)} scores for {len(passages)} passages")
    return scores


def status() -> Dict[str, Any]:
    """Whether the model is loaded, without loading it (or importing fastembed)."""
    with _state_lock:
        return {
            "model": settings.RERANK_MODEL,
            "loaded": _model is not None,
            "loaded_model": _model_name,
            "load_seconds": _load_seconds,
            "fastembed_installed": importlib.util.find_spec("fastembed") is not None,
            "last_error": _last_error,
        }


def reset() -> None:
    """Drop the loaded model and any remembered failure (tests / manual reload)."""
    global _model, _model_name, _load_seconds, _last_error, _failed_at
    with _state_lock:
        _model, _model_name, _load_seconds, _last_error, _failed_at = None, None, None, None, None
