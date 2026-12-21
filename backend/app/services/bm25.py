"""Lightweight, self-contained Okapi BM25 index.

Independent of Qdrant, Ollama and the retrieval pipeline. Chunks are keyed by
chunk id and grouped by document id so documents can be added, removed and
replaced incrementally. The index can be persisted to / loaded from JSON.

Persistence format (JSON, ``version`` 1)::

    {
      "version": 1,
      "tokenizer_version": 2,
      "chunks": [
        {"id": str, "document_id": str, "text": str, "metadata": {...},
         "tf": {term: int, ...}},
        ...                      # sorted by id for deterministic output
      ]
    }

Only chunk data and term frequencies are stored. Document frequencies, lengths
and the average length are derived on load, and BM25 parameters (k1, b) are
scoring settings, not index data.
"""
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

INDEX_VERSION = 1
TOKENIZER_VERSION = 2  # bump whenever tokenize() output changes: persisted indexes then rebuild
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


class BM25IndexError(Exception):
    """Raised when a persisted index is malformed or incompatible."""


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------

_WORD = re.compile(r"\w+")
# Technical compounds kept whole in addition to their parts:
#   call-like expressions  O(V+E), deg(v_i)
#   hyphenated terms       breadth-first, layer-by-layer
_COMPOUND = re.compile(r"\w+\([^()\s]*\)|\w+(?:-\w+)+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])")


def tokenize(text: Optional[str]) -> List[str]:
    """Tokenize text for BM25. Returns tokens in order, repeats preserved.

    Rules (no stemming, no stop-word removal; BM25's IDF handles common words):
      * NFKC-normalised and lower-cased.
      * Every ``\\w+`` run is a token, including 1-character symbols (L, D, A).
      * Snake_case and subscripted identifiers also emit their parts:
        ``A_i`` -> ``a_i``, ``a``, ``i``.
      * camelCase also emits its parts of 2+ characters:
        ``toArray`` -> ``toarray``, ``to``, ``array``; ``fRance`` -> ``france``, ``rance``.
      * Call-like and hyphenated compounds are kept whole plus their parts:
        ``O(V+E)`` -> ``o(v+e)``, ``o``, ``v``, ``e``;
        ``breadth-first`` -> ``breadth-first``, ``breadth``, ``first``.
    """
    if not text:
        return []
    text = unicodedata.normalize("NFKC", text)

    tokens: List[str] = []

    for match in _COMPOUND.finditer(text):
        tokens.append(match.group(0).lower())

    for match in _WORD.finditer(text):
        word = match.group(0)
        tokens.append(word.lower())
        if "_" in word:
            tokens.extend(p.lower() for p in word.split("_") if p)
        parts = _CAMEL_BOUNDARY.split(word)
        if len(parts) > 1:
            # Skip 1-character fragments: they are rarely meaningful and a
            # mixed-case typo such as "fRance" would otherwise yield "f", which
            # matches unrelated symbols (e.g. "F" in a formula).
            tokens.extend(p.lower() for p in parts if len(p) > 1)

    return tokens


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------

class BM25Index:
    """In-memory BM25 index with incremental add/remove and JSON persistence."""

    def __init__(self, k1: float = DEFAULT_K1, b: float = DEFAULT_B):
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        # chunk_id -> {"document_id", "text", "metadata", "tf": Counter, "length": int}
        self._chunks: Dict[str, Dict[str, Any]] = {}
        self._doc_chunks: Dict[str, Set[str]] = {}
        self._postings: Dict[str, Set[str]] = {}   # term -> chunk ids containing it
        self._total_length = 0

    # -- inspection --------------------------------------------------------

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    @property
    def num_documents(self) -> int:
        return len(self._doc_chunks)

    def document_ids(self) -> List[str]:
        return sorted(self._doc_chunks)

    def chunk_ids(self, document_id: Optional[str] = None) -> List[str]:
        if document_id is None:
            return sorted(self._chunks)
        return sorted(self._doc_chunks.get(document_id, ()))

    def has_document(self, document_id: str) -> bool:
        return document_id in self._doc_chunks

    def has_chunk(self, chunk_id: str) -> bool:
        return chunk_id in self._chunks

    # -- mutation ----------------------------------------------------------

    def add_document(self, document_id: str, chunks: Iterable[Mapping[str, Any]]) -> int:
        """Index all chunks of a document, replacing any previous version.

        Each chunk is a mapping with ``id`` and ``text`` and optional ``metadata``.
        Existing chunks of ``document_id`` are removed first, so replacing a
        document never leaves stale chunks. Duplicate chunk ids within ``chunks``
        collapse to the last occurrence; a chunk id previously owned by another
        document is moved to this one. Returns the number of chunks indexed.
        """
        if not document_id:
            raise ValueError("document_id is required")

        prepared: Dict[str, Dict[str, Any]] = {}
        for chunk in chunks:
            chunk_id = chunk.get("id")
            if not chunk_id:
                raise ValueError("Every chunk requires a non-empty 'id'")
            text = chunk.get("text") or ""
            if not isinstance(text, str):
                raise ValueError(f"Chunk '{chunk_id}' text must be a string")
            prepared[chunk_id] = {
                "document_id": document_id,
                "text": text,
                "metadata": dict(chunk.get("metadata") or {}),
            }

        self.remove_document(document_id)
        for chunk_id, data in prepared.items():
            self._insert(chunk_id, data["document_id"], data["text"], data["metadata"],
                         Counter(tokenize(data["text"])))
        return len(prepared)

    def remove_document(self, document_id: str) -> int:
        """Remove every chunk of a document. Returns the number removed."""
        chunk_ids = list(self._doc_chunks.get(document_id, ()))
        for chunk_id in chunk_ids:
            self._remove_chunk(chunk_id)
        return len(chunk_ids)

    def clear(self) -> None:
        self._chunks.clear()
        self._doc_chunks.clear()
        self._postings.clear()
        self._total_length = 0

    def _insert(self, chunk_id: str, document_id: str, text: str,
                metadata: Dict[str, Any], tf: Counter) -> None:
        if chunk_id in self._chunks:          # id owned by another document: move it
            self._remove_chunk(chunk_id)
        length = sum(tf.values())
        self._chunks[chunk_id] = {
            "document_id": document_id,
            "text": text,
            "metadata": metadata,
            "tf": tf,
            "length": length,
        }
        self._doc_chunks.setdefault(document_id, set()).add(chunk_id)
        for term in tf:
            self._postings.setdefault(term, set()).add(chunk_id)
        self._total_length += length

    def _remove_chunk(self, chunk_id: str) -> None:
        chunk = self._chunks.pop(chunk_id, None)
        if chunk is None:
            return
        self._total_length -= chunk["length"]
        for term in chunk["tf"]:
            posting = self._postings.get(term)
            if posting is not None:
                posting.discard(chunk_id)
                if not posting:
                    del self._postings[term]
        doc_set = self._doc_chunks.get(chunk["document_id"])
        if doc_set is not None:
            doc_set.discard(chunk_id)
            if not doc_set:
                del self._doc_chunks[chunk["document_id"]]

    # -- search ------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
        min_score: float = 0.0,
        required_terms: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return up to ``top_k`` chunks ranked by BM25 score (best first).

        Only chunks sharing at least one term with the query and scoring
        strictly above ``min_score`` are returned. If ``required_terms`` is given
        (already-tokenized, lower-case terms), a chunk must also contain at least
        one of them; this filter is applied before ranking, so it never removes
        candidates that would otherwise rank below the top-k cut. An empty
        ``required_terms`` collection matches nothing.

        IDF is computed over the whole corpus even when ``document_id`` filters
        the candidates, so scores do not depend on the filter. Ties break on
        chunk id (deterministic).

        Each result: ``id``, ``document_id``, ``text``, ``metadata``, ``score``,
        ``matched_terms`` (the query terms present in the chunk).
        """
        if top_k <= 0 or not self._chunks:
            return []
        query_terms = sorted(set(tokenize(query)))
        if not query_terms:
            return []

        allowed: Optional[Set[str]] = None
        if required_terms is not None:
            allowed = set()
            for term in set(required_terms):
                allowed |= self._postings.get(term, set())
            if not allowed:
                return []

        n_docs = len(self._chunks)
        avgdl = self._total_length / n_docs if n_docs else 0.0
        scores: Dict[str, float] = {}
        matched: Dict[str, List[str]] = {}

        for term in query_terms:
            posting = self._postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for chunk_id in posting:
                if allowed is not None and chunk_id not in allowed:
                    continue
                chunk = self._chunks[chunk_id]
                if document_id is not None and chunk["document_id"] != document_id:
                    continue
                tf = chunk["tf"][term]
                norm = 1.0 - self.b + (self.b * chunk["length"] / avgdl if avgdl > 0 else 0.0)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + idf * (
                    tf * (self.k1 + 1.0) / (tf + self.k1 * norm)
                )
                matched.setdefault(chunk_id, []).append(term)

        ranked = sorted(
            ((cid, s) for cid, s in scores.items() if s > min_score),
            key=lambda item: (-item[1], item[0]),
        )[:top_k]

        results = []
        for chunk_id, score in ranked:
            chunk = self._chunks[chunk_id]
            results.append({
                "id": chunk_id,
                "document_id": chunk["document_id"],
                "text": chunk["text"],
                "metadata": dict(chunk["metadata"]),
                "score": score,
                "matched_terms": matched[chunk_id],   # query terms found in this chunk (sorted)
            })
        return results

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": INDEX_VERSION,
            "tokenizer_version": TOKENIZER_VERSION,
            "chunks": [
                {
                    "id": chunk_id,
                    "document_id": c["document_id"],
                    "text": c["text"],
                    "metadata": c["metadata"],
                    "tf": dict(sorted(c["tf"].items())),
                }
                for chunk_id, c in sorted(self._chunks.items())
            ],
        }

    def save(self, path: str) -> None:
        """Atomically write the index to ``path`` (temp file + rename)."""
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".bm25_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, ensure_ascii=False)
            os.replace(tmp_path, path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    @classmethod
    def from_dict(cls, data: Any, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> "BM25Index":
        if not isinstance(data, dict):
            raise BM25IndexError("Index root must be a JSON object")
        if data.get("version") != INDEX_VERSION:
            raise BM25IndexError(f"Unsupported index version: {data.get('version')!r}")
        if data.get("tokenizer_version") != TOKENIZER_VERSION:
            raise BM25IndexError(
                f"Index built with tokenizer version {data.get('tokenizer_version')!r}; "
                f"rebuild required (current: {TOKENIZER_VERSION})"
            )
        chunks = data.get("chunks")
        if not isinstance(chunks, list):
            raise BM25IndexError("'chunks' must be a list")

        index = cls(k1=k1, b=b)
        seen: Set[str] = set()
        for position, entry in enumerate(chunks):
            if not isinstance(entry, dict):
                raise BM25IndexError(f"Chunk #{position} is not an object")
            chunk_id = entry.get("id")
            document_id = entry.get("document_id")
            text = entry.get("text")
            metadata = entry.get("metadata")
            tf = entry.get("tf")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise BM25IndexError(f"Chunk #{position} has an invalid 'id'")
            if not isinstance(document_id, str) or not document_id:
                raise BM25IndexError(f"Chunk '{chunk_id}' has an invalid 'document_id'")
            if not isinstance(text, str):
                raise BM25IndexError(f"Chunk '{chunk_id}' has an invalid 'text'")
            if not isinstance(metadata, dict):
                raise BM25IndexError(f"Chunk '{chunk_id}' has invalid 'metadata'")
            if not isinstance(tf, dict) or not all(
                isinstance(t, str) and isinstance(n, int) and not isinstance(n, bool) and n > 0
                for t, n in tf.items()
            ):
                raise BM25IndexError(f"Chunk '{chunk_id}' has invalid term frequencies")
            if chunk_id in seen:
                raise BM25IndexError(f"Duplicate chunk id '{chunk_id}' in index")
            seen.add(chunk_id)
            index._insert(chunk_id, document_id, text, metadata, Counter(tf))
        return index

    @classmethod
    def load(cls, path: str, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> "BM25Index":
        """Load an index from ``path``.

        A missing file yields a new empty index. A file that exists but is
        unreadable, not valid JSON, or structurally invalid raises
        :class:`BM25IndexError` so the caller can decide to rebuild.
        """
        if not os.path.exists(path):
            return cls(k1=k1, b=b)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:   # ValueError covers JSONDecodeError/UnicodeDecodeError
            raise BM25IndexError(f"Failed to read BM25 index '{path}': {e}") from e
        return cls.from_dict(data, k1=k1, b=b)
