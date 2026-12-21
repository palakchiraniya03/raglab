"""Stage B3: grounding wired into POST /api/rag/ask (warn / off / enforce-as-warn, fail open).

The checks recommend; they never change an answer here. "supported" means term presence only.
"""
import hashlib
import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services import grounding_adapter as adapter
from app.schemas import GroundingInfo
from app.services.grounding_adapter import (
    MAX_ANSWER_CHARS, MAX_EVIDENCE_CHUNKS, MAX_QUESTION_CHARS, build_grounding_info,
)

client = TestClient(app)

APOLLO = ("The Apollo program was a NASA human spaceflight initiative. Apollo 11 was the first mission "
          "to land humans on the Moon. Neil Armstrong and Buzz Aldrin walked on the lunar surface. "
          "The landing took place in July 1969.")
MARS_QUESTION = "Who was the first astronaut to walk on Mars? Provide the source supporting your answer."
MARS_ANSWER = "The first astronaut to walk on Mars was Neil Armstrong. [Source 1]"


def chunk(text, filename="apollo.txt", page=None, idx=0):
    return {"text": text, "score": 0.9,
            "metadata": {"document_id": "d1", "filename": filename, "file_type": "txt", "page": page,
                         "chunk_index": idx, "char_start": 0, "char_end": len(text)}}


@pytest.fixture
def ask():
    """ask(query, chunks, answer, mode="warn", **body) -> (response, mocks)."""
    def run(query, chunks, answer, mode="warn", **body):
        with patch("app.api.rag.log_activity") as log, \
             patch("app.api.rag.generate_text", new_callable=AsyncMock) as gen, \
             patch("app.api.rag.search_chunks", new_callable=AsyncMock) as search, \
             patch.object(settings, "GROUNDING_MODE", mode):
            search.return_value = chunks
            gen.return_value = answer
            response = client.post("/api/rag/ask", json={"query": query, "top_k": 5, **body})
        return response, {"log": log, "gen": gen, "search": search}
    return run


def codes(data):
    return [f["code"] for f in data["grounding"]["findings"]]


# ------------------------------------------------------------ core behaviour


def test_mars_false_premise_is_flagged_and_the_answer_is_untouched(ask):
    r, m = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER)
    data = r.json()
    assert r.status_code == 200 and data["answer"] == MARS_ANSWER
    g = data["grounding"]
    assert g["status"] == "rejected" and g["mode"] == "warn" and g["answer_replaced"] is False
    assert g["original_answer"] is None
    assert {"premise_term_absent", "answer_term_absent"} <= set(codes(data))
    assert g["cited_sources"] == [1] and g["invalid_citations"] == []
    assert len(data["sources"]) == 1


def test_faithful_answer_is_supported(ask):
    r, _ = ask("When did Apollo 11 land on the Moon?", [chunk(APOLLO)],
               "Apollo 11 landed on the Moon in July 1969. [Source 1]")
    g = r.json()["grounding"]
    assert g["status"] == "supported" and g["cited_sources"] == [1] and not g["abstained"]
    assert "does not verify" in g["note"].lower() or "do not verify" in g["note"].lower()


def test_abstention_is_not_checked_and_never_supported(ask):
    r, _ = ask(MARS_QUESTION, [chunk(APOLLO)], "The text does not mention Mars.")
    g = r.json()["grounding"]
    assert g["status"] == "not_checked" and g["abstained"] is True
    assert "abstention" in codes(r.json()) and "premise_term_absent" in codes(r.json())
    r2, _ = ask("When did Apollo 11 land on the Moon?", [chunk(APOLLO)],
                "I'm sorry, but I could not find any relevant information in the provided documents.")
    assert r2.json()["grounding"]["status"] == "not_checked"


def test_latency_is_measured(ask):
    r, _ = ask("When did Apollo 11 land on the Moon?", [chunk(APOLLO)], "Apollo 11 landed in July 1969. [Source 1]")
    latency = r.json()["grounding"]["latency_ms"]
    assert isinstance(latency, float) and 0 <= latency < 5000


# ------------------------------------------------ evidence scope and numbering


def five_chunks():
    return [chunk("Alpha one text about Apollo.", "a.txt", 1, 0),
            chunk("Beta two text about the Moon.", "b.txt", 2, 1),
            chunk("Gamma three text about Armstrong.", "c.txt", 3, 2),
            chunk("Zorblax is a fictional element named only in the fourth chunk.", "d.txt", 4, 3),
            chunk("Delta five text.", "e.txt", 5, 4)]


def test_premise_sees_all_retrieved_chunks_but_the_answer_only_the_shown_ones(ask):
    r, m = ask("What is Zorblax?", five_chunks(), "The element Zorblax is fictional. [Source 1]")
    data = r.json()
    assert len(data["sources"]) == 3                                   # chunk 4 was not shown
    assert "premise_term_absent" not in codes(data)                    # premise: found in chunk 4
    absent = [f["term"] for f in data["grounding"]["findings"] if f["code"] == "answer_term_absent"]
    assert absent == ["zorblax"]                                       # answer: not in the prompt
    assert data["grounding"]["status"] == "rejected"
    prompt = m["gen"].call_args[1]["prompt"]
    assert "named only in the fourth chunk" not in prompt and "[Source 4]" not in prompt


def test_separate_evidence_indexes_and_references_for_both_stages(ask):
    seen = {}
    real_index = adapter.build_evidence_index
    real_pre, real_post = adapter.check_premise, adapter.check_answer

    def spy_index(texts):
        seen.setdefault("indexes", []).append(len(texts))
        return real_index(texts)

    def spy_pre(q, idx, refs=None):
        seen["pre_refs"] = list(refs or [])
        return real_pre(q, idx, refs)

    def spy_post(a, idx, n_sources=None, references=None):
        seen["post_refs"], seen["n"] = list(references or []), n_sources
        return real_post(a, idx, n_sources, references)

    with patch.object(adapter, "build_evidence_index", spy_index), patch.object(adapter, "check_premise", spy_pre), \
         patch.object(adapter, "check_answer", spy_post):
        ask("Who is Armstrong?", five_chunks(), "Armstrong is described. [Source 3]")
    assert seen["indexes"] == [5, 3]                                   # all retrieved, then the shown three
    assert seen["n"] == 3
    assert "d.txt" in seen["pre_refs"] and "d.txt" not in seen["post_refs"]
    assert seen["post_refs"] == ["a.txt", "Page 1", "b.txt", "Page 2", "c.txt", "Page 3"]


def test_source_numbering_and_citation_attribution_follow_the_prompt(ask):
    r, m = ask("What is Gamma?", five_chunks(), "The section on Gamma is covered. [Source 3]")
    g = r.json()["grounding"]
    assert g["status"] == "supported" and g["cited_sources"] == [3]
    prompt = m["gen"].call_args[1]["prompt"]
    assert prompt.index("[Source 3]\nFilename: c.txt") < prompt.index("Gamma three text")
    wrong, _ = ask("What is Gamma?", five_chunks(), "The section on Gamma is covered. [Source 1]")
    assert wrong.json()["grounding"]["status"] == "warning"
    assert "citation_misattributed" in codes(wrong.json())
    beyond, _ = ask("What is Gamma?", five_chunks(), "The section on Gamma is covered. [Source 4]")
    g = beyond.json()["grounding"]
    assert g["invalid_citations"] == [4] and g["cited_sources"] == [] and g["status"] == "rejected"


# ------------------------------------------------------------ metadata references


def test_metadata_does_not_support_a_claim_but_literal_references_are_allowed(ask):
    r, _ = ask("Who walked on Mars?", [chunk(APOLLO, "mars-mission.txt")],
               "Neil Armstrong walked on Mars. [Source 1]")
    assert r.json()["grounding"]["status"] == "rejected"
    ok, _ = ask("When did Apollo 11 land?", [chunk(APOLLO, "apollo-notes.txt", 2)],
                "According to Page: 2 of apollo-notes.txt, Apollo 11 landed in July 1969. [Source 1]")
    assert ok.json()["grounding"]["status"] == "supported"


# ----------------------------------------------------------------------- modes


def test_off_mode_never_calls_the_adapter(ask):
    with patch("app.api.rag.build_grounding_info") as built, \
         patch.object(adapter, "check_premise") as pre, patch.object(adapter, "check_answer") as post:
        r, m = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER, mode="off")
    assert r.status_code == 200 and r.json()["grounding"] is None and r.json()["answer"] == MARS_ANSWER
    built.assert_not_called()                                    # the adapter itself, not just the checks
    pre.assert_not_called(); post.assert_not_called()
    assert "grounding_mode" not in m["log"].call_args[1]["details"]


def test_warn_and_enforce_do_call_the_adapter_once(ask):
    for mode in ("warn", "enforce"):
        with patch("app.api.rag.build_grounding_info", wraps=build_grounding_info) as built:
            ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER, mode=mode)
        built.assert_called_once()
        assert built.call_args[0][0] == mode


def test_enforce_is_warn_only_in_b3_but_reports_the_configured_mode(ask):
    r, _ = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER, mode="enforce")
    data = r.json()
    g = data["grounding"]
    assert g["mode"] == "enforce" and g["status"] == "rejected"
    assert g["answer_replaced"] is False and g["original_answer"] is None and data["answer"] == MARS_ANSWER
    assert "not active" in g["note"]
    warn, _ = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER, mode="warn")
    assert "not active" not in warn.json()["grounding"]["note"]


def test_unknown_mode_values_do_nothing():
    assert build_grounding_info("bogus", "q", [], [], "a") is None
    assert build_grounding_info(None, "q", [], [], "a") is None
    assert build_grounding_info("off", "q", [], [], "a") is None


def test_every_mode_leaves_answer_prompt_hash_and_sources_identical(ask):
    outcomes = {}
    for mode in ("off", "warn", "enforce"):
        r, m = ask(MARS_QUESTION, [chunk(APOLLO), chunk("More Apollo text.", "b.txt", 2, 1)], MARS_ANSWER, mode=mode)
        data = r.json()
        outcomes[mode] = (data["answer"], data["sources"], data["reproducibility"], data["retrieval_strategy"],
                          m["gen"].call_args[1]["prompt"], m["log"].call_args[1]["details"]["prompt_hash"])
    assert outcomes["off"] == outcomes["warn"] == outcomes["enforce"]
    prompt = outcomes["off"][4]
    assert outcomes["off"][5] == hashlib.sha256(prompt.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- fail open


def test_a_failing_check_returns_a_generic_not_checked_result_and_the_answer(ask, caplog):
    with patch.object(adapter, "check_premise", side_effect=RuntimeError("secret internal detail")):
        with caplog.at_level("WARNING"):
            r, _ = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER)
    data = r.json()
    assert r.status_code == 200 and data["answer"] == MARS_ANSWER
    assert data["grounding"]["status"] == "not_checked" and codes(data) == ["grounding_error"]
    assert "secret internal detail" not in r.text and "Traceback" not in r.text
    assert any("Grounding check failed" in rec.getMessage() for rec in caplog.records)   # logged, not returned


def test_an_unexpected_adapter_failure_leaves_grounding_empty_and_the_answer_intact(ask):
    with patch("app.api.rag.build_grounding_info", side_effect=RuntimeError("boom")):
        r, _ = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER)
    assert r.status_code == 200 and r.json()["answer"] == MARS_ANSWER and r.json()["grounding"] is None
    assert "boom" not in r.text


@pytest.mark.parametrize("junk", [object(), {"status": "supported", "mode": "warn"}, "supported", 42, [], True,
                                  type("Fake", (), {"mode": "warn", "status": "supported", "stage": "post"})()])
def test_a_malformed_adapter_result_is_ignored(ask, junk):
    with patch("app.api.rag.build_grounding_info", return_value=junk):
        r, m = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER)
    data = r.json()
    assert r.status_code == 200 and data["answer"] == MARS_ANSWER and data["grounding"] is None
    assert data["sources"][0]["text"] == APOLLO
    details = m["log"].call_args[1]["details"]                    # activity logging unaffected
    assert "grounding_mode" not in details and details["prompt_hash"]


def test_a_real_grounding_info_result_is_accepted(ask):
    fixed = GroundingInfo(status="warning", mode="warn", stage="post")
    with patch("app.api.rag.build_grounding_info", return_value=fixed):
        r, m = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER)
    assert r.json()["grounding"]["status"] == "warning"
    assert m["log"].call_args[1]["details"]["grounding_status"] == "warning"


def test_even_failing_to_build_the_error_result_returns_none():
    with patch.object(adapter, "check_premise", side_effect=RuntimeError("x")), \
         patch.object(adapter, "_not_checked", side_effect=RuntimeError("y")):
        assert build_grounding_info("warn", "q", [chunk("t")], [chunk("t")], "a") is None


def test_malformed_chunks_do_not_break_the_adapter():
    info = build_grounding_info("warn", "What is Mars?", [None, {"text": None}, object()], [None], "It is red. [Source 1]")
    assert info is not None and info.status in ("not_checked", "rejected", "warning", "supported")


# ------------------------------------------------- zero sources, compare, errors


def test_zero_sources_skip_grounding(ask):
    r, m = ask(MARS_QUESTION, [], "unused")
    data = r.json()
    assert r.status_code == 200 and data["grounding"] is None and data["sources"] == []
    assert "could not find any relevant information" in data["answer"]
    m["gen"].assert_not_called()


def test_compare_operation_is_unchanged(ask):
    with patch("app.api.rag.build_grounding_info") as built:
        r, m = ask("Compare the two", [chunk(APOLLO), chunk("Other.", "b.txt", 1, 1)], "They differ. [Source 1]",
                   operation="compare")
    assert r.status_code == 200 and r.json()["grounding"] is None
    built.assert_not_called()
    assert "grounding_mode" not in m["log"].call_args[1]["details"]


def test_other_operations_use_the_ask_prompt_and_are_checked(ask):
    r, _ = ask("When did Apollo 11 land?", [chunk(APOLLO)], "In July 1969. [Source 1]", operation="ask")
    assert r.json()["grounding"]["status"] == "supported"


def test_generation_and_retrieval_errors_are_unchanged():
    from app.services.generation import GenerationError
    from app.services.retrieval import RetrievalError
    with patch("app.api.rag.search_chunks", new_callable=AsyncMock, side_effect=RetrievalError("down")):
        assert client.post("/api/rag/ask", json={"query": "q"}).status_code == 500
    with patch("app.api.rag.search_chunks", new_callable=AsyncMock, return_value=[chunk(APOLLO)]), \
         patch("app.api.rag.generate_text", new_callable=AsyncMock, side_effect=GenerationError("x")), \
         patch("app.api.rag.build_grounding_info") as built:
        assert client.post("/api/rag/ask", json={"query": "q"}).status_code == 502
        built.assert_not_called()


# --------------------------------------------------------------- activity log


def test_activity_log_records_grounding_mode_status_and_stage(ask):
    r, m = ask(MARS_QUESTION, [chunk(APOLLO)], MARS_ANSWER)
    details = m["log"].call_args[1]["details"]
    g = r.json()["grounding"]
    assert (details["grounding_mode"], details["grounding_status"], details["grounding_stage"]) == (
        "warn", g["status"], g["stage"])
    assert details["prompt_hash"] and details["selected_source_count"] == 1
    assert set(details) == {"query", "top_k", "retrieval_strategy", "selected_source_count", "answer_generated",
                            "prompt_hash", "grounding_mode", "grounding_status", "grounding_stage"}


def test_audit_hash_chain_still_verifies_with_grounding_fields(tmp_path, monkeypatch):
    from app.services import activity_log
    log_path = str(tmp_path / "audit.jsonl")
    monkeypatch.setattr(activity_log, "LOG_FILE_PATH", log_path)
    with patch("app.api.rag.generate_text", new_callable=AsyncMock, return_value=MARS_ANSWER), \
         patch("app.api.rag.search_chunks", new_callable=AsyncMock, return_value=[chunk(APOLLO)]):
        for _ in range(2):
            assert client.post("/api/rag/ask", json={"query": MARS_QUESTION}).status_code == 200
    events = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
    assert len(events) == 2 and events[1]["previous_hash"] == events[0]["self_hash"]
    assert events[0]["details"]["grounding_status"] == "rejected"


# ---------------------------------------------------------------- input limits


def test_oversized_question_is_not_checked_and_not_truncated(ask):
    question = "Who walked on Mars? " + "x" * MAX_QUESTION_CHARS
    r, _ = ask(question, [chunk(APOLLO)], MARS_ANSWER)
    data = r.json()
    assert data["answer"] == MARS_ANSWER
    assert data["grounding"]["status"] == "not_checked" and codes(data) == ["input_too_large"]


def test_oversized_answer_is_not_checked_and_returned_whole(ask):
    answer = "Neil Armstrong walked on Mars. [Source 1] " + "y " * MAX_ANSWER_CHARS
    r, _ = ask("Who walked on Mars?", [chunk(APOLLO)], answer)
    data = r.json()
    assert data["answer"] == answer
    assert data["grounding"]["status"] == "not_checked" and codes(data) == ["input_too_large"]


def test_inputs_at_exactly_the_limits_are_checked():
    question = ("Who walked on Mars? " + "z" * MAX_QUESTION_CHARS)[:MAX_QUESTION_CHARS]
    answer = ("Neil Armstrong walked on Mars. [Source 1] " + "w " * MAX_ANSWER_CHARS)[:MAX_ANSWER_CHARS]
    assert len(question) == MAX_QUESTION_CHARS and len(answer) == MAX_ANSWER_CHARS
    info = build_grounding_info("warn", question, [chunk(APOLLO)], [chunk(APOLLO)], answer)
    assert info.status == "rejected" and "input_too_large" not in [f.code for f in info.findings]


def test_the_limits_keep_the_checks_fast():
    import time
    answer = ("Neil Armstrong walked on Mars in 1969 [Source 1]. See apollo.txt Page 1, NASA said so. " * 400)[:MAX_ANSWER_CHARS]
    question = ("Who was Neil Armstrong on Mars? " * 100)[:MAX_QUESTION_CHARS]
    chunks = [chunk(APOLLO)] * 5
    start = time.perf_counter()
    info = build_grounding_info("warn", question, chunks, chunks[:3], answer)
    assert info.status == "rejected" and time.perf_counter() - start < 5


def test_too_many_retrieved_chunks_are_not_checked_and_not_truncated(ask):
    chunks = [chunk(APOLLO, f"f{i}.txt", None, i) for i in range(MAX_EVIDENCE_CHUNKS + 1)]
    with patch.object(adapter, "build_evidence_index") as index, patch.object(adapter, "check_premise") as pre, \
         patch.object(adapter, "check_answer") as post:
        r, m = ask(MARS_QUESTION, chunks, MARS_ANSWER, top_k=MAX_EVIDENCE_CHUNKS + 1)
    data = r.json()
    assert r.status_code == 200 and data["answer"] == MARS_ANSWER and len(data["sources"]) == 3
    assert data["grounding"]["status"] == "not_checked" and codes(data) == ["input_too_large"]
    index.assert_not_called(); pre.assert_not_called(); post.assert_not_called()     # nothing indexed or checked
    assert m["log"].call_args[1]["details"]["grounding_status"] == "not_checked"


def test_exactly_the_maximum_number_of_chunks_is_checked(ask):
    chunks = [chunk(APOLLO, f"f{i}.txt", None, i) for i in range(MAX_EVIDENCE_CHUNKS)]
    r, _ = ask(MARS_QUESTION, chunks, MARS_ANSWER, top_k=MAX_EVIDENCE_CHUNKS)
    data = r.json()
    assert data["grounding"]["status"] == "rejected" and "input_too_large" not in codes(data)


def test_adapter_checks_the_chunk_count_before_indexing_anything():
    many = [chunk(APOLLO)] * (MAX_EVIDENCE_CHUNKS + 1)
    with patch.object(adapter, "build_evidence_index") as index:
        info = build_grounding_info("warn", "q", many, many[:3], "a")
        assert info.status == "not_checked" and info.findings[0].code == "input_too_large"
        assert build_grounding_info("warn", "q", many[:3], many, "a").findings[0].code == "input_too_large"
        index.assert_not_called()
