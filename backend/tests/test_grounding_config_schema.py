"""Stage B1: GROUNDING_MODE setting and the GroundingInfo response schema.

These tests cover configuration and serialisation only. The grounding service is not wired
into the query pipeline in B1, so the endpoint tests assert that existing behaviour is
unchanged and that the new optional field is simply null.
"""
from typing import get_args
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.main import app
from app.schemas import GroundingFinding, GroundingInfo, RAGResponse, RetrievalResult

client = TestClient(app)

PRE_B1_RESPONSE_KEYS = {
    "answer", "sources", "reproducibility", "retrieval_strategy", "retrieval_note",
    "retrieval_latency", "rerank_latency",
}


def fresh_settings(monkeypatch, **env):
    """Settings without reading any .env file, so the result depends only on the arguments."""
    monkeypatch.delenv("GROUNDING_MODE", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)


# ---------------------------------------------------------------- configuration


def test_default_mode_is_warn(monkeypatch):
    assert fresh_settings(monkeypatch).GROUNDING_MODE == "warn"


def test_valid_modes_are_exactly_off_warn_enforce():
    assert get_args(Settings.model_fields["GROUNDING_MODE"].annotation) == ("off", "warn", "enforce")


@pytest.mark.parametrize("mode", ["off", "warn", "enforce"])
def test_each_valid_mode_can_be_set_from_the_environment(monkeypatch, mode):
    assert fresh_settings(monkeypatch, GROUNDING_MODE=mode).GROUNDING_MODE == mode


@pytest.mark.parametrize("bad", ["strict", "on", "", "WARN", "Warn", "true", "0"])
def test_invalid_modes_are_rejected(monkeypatch, bad):
    with pytest.raises(ValidationError):
        fresh_settings(monkeypatch, GROUNDING_MODE=bad)


def test_setting_does_not_affect_existing_defaults(monkeypatch):
    s = fresh_settings(monkeypatch)
    assert s.RAG_MAX_CONTEXT_CHUNKS == 3
    assert s.RETRIEVAL_STRATEGY == "dense"
    assert s.RETRIEVAL_SCORE_THRESHOLD == 0.50
    assert s.GENERATION_MODEL == "gemma3:1b"


# ------------------------------------------------------------------ GroundingInfo


def test_grounding_info_field_set_is_the_agreed_contract():
    assert set(GroundingInfo.model_fields) == {
        "status", "mode", "stage", "findings", "cited_sources", "invalid_citations",
        "abstained", "answer_replaced", "original_answer", "latency_ms", "note",
    }
    assert set(GroundingFinding.model_fields) == {"code", "severity", "term", "detail"}


def test_minimal_grounding_info_has_safe_defaults():
    info = GroundingInfo(status="supported", mode="warn")
    assert info.stage is None
    assert info.findings == [] and info.cited_sources == [] and info.invalid_citations == []
    assert info.abstained is False and info.answer_replaced is False
    assert info.original_answer is None and info.latency_ms is None
    assert "term presence" in info.note and "not verify" in info.note


def test_required_fields():
    with pytest.raises(ValidationError):
        GroundingInfo(mode="warn")
    with pytest.raises(ValidationError):
        GroundingInfo(status="supported")


@pytest.mark.parametrize("status", ["not_checked", "supported", "warning", "rejected"])
def test_every_status_is_accepted(status):
    assert GroundingInfo(status=status, mode="enforce").status == status


@pytest.mark.parametrize("kwargs", [
    {"status": "ok", "mode": "warn"},
    {"status": "supported", "mode": "off"},            # "off" means no object at all
    {"status": "supported", "mode": "strict"},
    {"status": "supported", "mode": "warn", "stage": "mid"},
])
def test_invalid_enumerated_values_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        GroundingInfo(**kwargs)


def test_findings_validate_and_coerce_from_dicts():
    info = GroundingInfo(status="rejected", mode="warn", stage="pre", findings=[
        {"code": "premise_term_absent", "severity": "failure", "term": "mars",
         "detail": "'mars' (name) does not appear in the retrieved text."},
        {"code": "premise_terms_present", "severity": "info", "detail": "ok"},
    ])
    assert isinstance(info.findings[0], GroundingFinding)
    assert info.findings[0].term == "mars" and info.findings[1].term is None
    with pytest.raises(ValidationError):
        GroundingInfo(status="warning", mode="warn",
                      findings=[{"code": "x", "severity": "fatal", "detail": "d"}])
    with pytest.raises(ValidationError):
        GroundingFinding(code="x", severity="info")           # detail is required


def test_default_lists_are_not_shared_between_instances():
    a = GroundingInfo(status="supported", mode="warn")
    b = GroundingInfo(status="supported", mode="warn")
    a.findings.append(GroundingFinding(code="c", severity="info", detail="d"))
    a.cited_sources.append(1)
    assert b.findings == [] and b.cited_sources == []


def test_full_grounding_info_round_trips_through_json():
    info = GroundingInfo(
        status="rejected", mode="enforce", stage="post",
        findings=[{"code": "answer_term_absent", "severity": "failure", "term": "mars", "detail": "d"}],
        cited_sources=[1, 2], invalid_citations=[7], abstained=False, answer_replaced=True,
        original_answer="The first astronaut to walk on Mars was Neil Armstrong. [Source 1]",
        latency_ms=12.5,
    )
    assert GroundingInfo.model_validate_json(info.model_dump_json()) == info
    dumped = info.model_dump()
    assert dumped["findings"][0]["term"] == "mars" and dumped["invalid_citations"] == [7]


# -------------------------------------------------------- RAGResponse compatibility


def make_source():
    return RetrievalResult(text="t", score=0.9, metadata={"filename": "f.txt"})


def test_rag_response_without_grounding_is_unchanged_apart_from_a_null_field():
    r = RAGResponse(answer="a", sources=[make_source()])
    assert r.grounding is None
    dumped = r.model_dump()
    assert set(dumped) == PRE_B1_RESPONSE_KEYS | {"grounding"}
    assert dumped["grounding"] is None
    assert {k: dumped[k] for k in PRE_B1_RESPONSE_KEYS} == {
        "answer": "a", "sources": [make_source().model_dump()], "reproducibility": None,
        "retrieval_strategy": None, "retrieval_note": None, "retrieval_latency": None,
        "rerank_latency": None,
    }


def test_rag_response_accepts_grounding_as_object_or_dict():
    info = GroundingInfo(status="warning", mode="warn", stage="post")
    assert RAGResponse(answer="a", sources=[], grounding=info).grounding == info
    from_dict = RAGResponse(answer="a", sources=[], grounding={"status": "supported", "mode": "warn"})
    assert from_dict.grounding.status == "supported"
    with pytest.raises(ValidationError):
        RAGResponse(answer="a", sources=[], grounding={"status": "bogus", "mode": "warn"})


def test_old_style_payloads_still_validate():
    payload = {"answer": "a", "sources": [], "retrieval_strategy": "dense"}
    assert RAGResponse.model_validate(payload).grounding is None


def test_rag_response_serialises_nested_grounding():
    r = RAGResponse(answer="a", sources=[], grounding=GroundingInfo(
        status="warning", mode="warn", stage="pre",
        findings=[{"code": "premise_term_absent", "severity": "warning", "term": "mars", "detail": "d"}]))
    data = r.model_dump(mode="json")
    assert data["grounding"]["status"] == "warning"
    assert data["grounding"]["findings"][0]["term"] == "mars"
    assert data["answer"] == "a"


# ---------------------------------- endpoint: nothing is wired in, existing behaviour

CHUNK = {
    "text": "The Laplacian matrix is L = D - A.",
    "score": 0.95,
    "metadata": {"document_id": "d1", "filename": "math.txt", "file_type": "txt", "page": None,
                 "chunk_index": 0, "char_start": 0, "char_end": 34},
}


@patch("app.api.rag.log_activity")
@patch("app.api.rag.generate_text", new_callable=AsyncMock)
@patch("app.api.rag.search_chunks", new_callable=AsyncMock)
def test_endpoint_response_has_all_existing_keys_and_a_null_grounding(mock_search, mock_generate, _log):
    mock_search.return_value = [CHUNK]
    mock_generate.return_value = "The Laplacian matrix is L = D - A. [Source 1]"
    response = client.post("/api/rag/ask", json={"query": "What is the Laplacian matrix?", "top_k": 1})
    assert response.status_code == 200
    data = response.json()
    assert PRE_B1_RESPONSE_KEYS <= set(data)
    assert set(data) == PRE_B1_RESPONSE_KEYS | {"grounding"}
    assert data["grounding"]["mode"] == "warn" and data["grounding"]["status"] == "supported"   # wired in B3
    assert data["answer"] == "The Laplacian matrix is L = D - A. [Source 1]"
    assert data["sources"][0]["text"] == CHUNK["text"]
    mock_generate.assert_awaited_once()


@patch("app.api.rag.generate_text", new_callable=AsyncMock)
@patch("app.api.rag.search_chunks", new_callable=AsyncMock)
def test_endpoint_no_context_path_is_unchanged(mock_search, mock_generate):
    mock_search.return_value = []
    response = client.post("/api/rag/ask", json={"query": "anything", "top_k": 3})
    assert response.status_code == 200
    data = response.json()
    assert "could not find any relevant information" in data["answer"]
    assert data["sources"] == [] and data["grounding"] is None
    mock_generate.assert_not_called()


def test_openapi_schema_lists_the_optional_field():
    schema = client.get("/openapi.json").json()["components"]["schemas"]
    assert "GroundingInfo" in schema and "GroundingFinding" in schema
    assert "grounding" in schema["RAGResponse"]["properties"]
    assert "grounding" not in schema["RAGResponse"].get("required", [])
