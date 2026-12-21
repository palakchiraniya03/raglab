"""Glue between the RAG endpoint and the pure grounding checks (Stage B3).

:func:`build_grounding_info` runs the two checks on the right evidence, merges them and returns
the :class:`~app.schemas.GroundingInfo` attached to a response. It never raises and never changes
an answer: any failure becomes a ``not_checked`` result with a generic finding (fail open), and the
details go to the server log, not to the API response.

Evidence, in the order the endpoint has them:

* premise check - every retrieved chunk, *before* ``RAG_MAX_CONTEXT_CHUNKS`` slicing, so a term
  found only in a chunk the prompt dropped is not reported missing;
* answer check - only the chunks actually shown to the model, in prompt order, so ``[Source N]``
  is chunk N of that list.

Each stage gets its own evidence index, and ``evidence_references`` of the same chunks is passed
to both so that naming a shown file or page is not read as an unsupported term.

Input limits (safety, not relevance thresholds). The checks are linear in input length; measured
on the development CPU a 2,000-character question takes about 8 ms and a 20,000-character
answer about 75 ms (a 200,000-character answer about 0.8 s). The prompt asks for 1-2 sentence
answers, so anything longer than the limits is abnormal. Rather than silently truncating (which
could drop the very term that would have been flagged), an over-limit question or answer is
reported as ``not_checked`` with an ``input_too_large`` finding and is not examined at all.

The premise stage indexes every retrieved chunk, and ``top_k`` is chosen by the client, so the
number of retrieved chunks is bounded too: at most ``MAX_EVIDENCE_CHUNKS`` (the UI and the
evaluation use 5; 50 chunks took about 0.26 s, 1,000 about 5 s when measured). More than that is
reported the same way, before any evidence is indexed and without dropping any chunk.

Modes: ``off`` returns ``None``. ``warn`` attaches the result. ``enforce`` behaves exactly like
``warn`` in this stage (the answer is never replaced); the configured mode is still reported, with
a note that enforcement is not active.
"""
from __future__ import annotations

import logging
import time
from typing import Any, List, Optional, Sequence

from app.schemas import GroundingFinding, GroundingInfo
from app.services.grounding import (
    GroundingResult,
    build_evidence_index,
    check_answer,
    check_premise,
    evidence_references,
    evidence_texts,
    has_abstention,
    merge_stages,
)

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2_000
MAX_ANSWER_CHARS = 20_000
MAX_EVIDENCE_CHUNKS = 50

_ENFORCE_NOTE = (
    "Checks term presence in retrieved text only. They do not verify that an answer is true or "
    "entailed by the evidence. Enforcement is not active: the answer was not changed."
)


def _info(mode: str, status: str, stage: Optional[str], findings: List[GroundingFinding], started: float,
          **extra: Any) -> GroundingInfo:
    kwargs = dict(status=status, mode=mode, stage=stage, findings=findings,
                  latency_ms=round((time.perf_counter() - started) * 1000, 3), **extra)
    if mode == "enforce":
        kwargs["note"] = _ENFORCE_NOTE
    return GroundingInfo(**kwargs)


def _not_checked(mode: str, code: str, detail: str, started: float) -> GroundingInfo:
    return _info(mode, "not_checked", None, [GroundingFinding(code=code, severity="info", detail=detail)], started)


def _from_result(mode: str, result: GroundingResult, started: float) -> GroundingInfo:
    citations = result.citations
    return _info(
        mode, result.status, result.stage,
        [GroundingFinding(code=f.code, severity=f.severity, term=f.term, detail=f.detail) for f in result.findings],
        started,
        cited_sources=list(citations.cited) if citations else [],
        invalid_citations=list(citations.invalid) if citations else [],
        abstained=has_abstention(result),
        answer_replaced=False,
    )


def build_grounding_info(
    mode: Optional[str],
    question: Optional[str],
    retrieved_chunks: Sequence[Any],
    shown_sources: Sequence[Any],
    answer: Optional[str],
) -> Optional[GroundingInfo]:
    """Grounding result for one answered question, or ``None`` when grounding is off.

    ``retrieved_chunks``: all chunks the retrieval step returned (dicts or objects with
    ``text`` / ``metadata``). ``shown_sources``: the chunks placed in the prompt, in prompt order.
    """
    if mode not in ("warn", "enforce"):
        return None
    started = time.perf_counter()
    try:
        if (len(question or "") > MAX_QUESTION_CHARS or len(answer or "") > MAX_ANSWER_CHARS
                or len(retrieved_chunks) > MAX_EVIDENCE_CHUNKS or len(shown_sources) > MAX_EVIDENCE_CHUNKS):
            return _not_checked(
                mode, "input_too_large",
                f"The question (limit {MAX_QUESTION_CHARS} characters), the answer "
                f"(limit {MAX_ANSWER_CHARS}) or the retrieved evidence (limit {MAX_EVIDENCE_CHUNKS} chunks) "
                f"is too large to check; no check was made.", started)
        pre = check_premise(
            question,
            build_evidence_index(evidence_texts(retrieved_chunks)),
            evidence_references(retrieved_chunks),
        )
        post = check_answer(
            answer,
            build_evidence_index(evidence_texts(shown_sources)),
            n_sources=len(shown_sources),
            references=evidence_references(shown_sources),
        )
        return _from_result(mode, merge_stages(pre, post), started)
    except Exception:  # fail open: grounding must never break the answer
        logger.warning("Grounding check failed; the answer is returned unchecked.", exc_info=True)
        try:
            return _not_checked(mode, "grounding_error", "The grounding check could not be completed.", started)
        except Exception:
            logger.warning("Could not build the grounding error result.", exc_info=True)
            return None
