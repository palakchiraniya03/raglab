"""Mechanics of the grounding contract runner (Stage C, M2).

These tests check the runner and the frozen dataset's structure, not the checker's verdict on the
seed cases: whether the contracts of the 46 cases hold is reported by running
``python evaluation/grounding/run_contract.py`` (exit code 1 on any mismatch), and mismatches are
triaged there. Nothing here depends on, hides or excuses a mismatch, and the labels are never edited.
The few tests that call the adapter use tiny synthetic cases whose behaviour is documented and
covered by the existing grounding tests.
"""
import copy
import importlib.util
import json
import os

import pytest

from app.schemas import GroundingFinding, GroundingInfo
from app.services.grounding import evidence_references, evidence_texts

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER_PATH = os.path.join(BACKEND_DIR, "evaluation", "grounding", "run_contract.py")

_spec = importlib.util.spec_from_file_location("grounding_run_contract", RUNNER_PATH)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def make_case(cid="t-1", answer="", status="not_checked", stage="post",
              include=("empty_answer",), exclude=(), category="empty_or_no_evidence", shown=1):
    case = {
        "id": cid, "category": category, "rule_ids": ["R-A1"],
        "question": "Who walked on the Moon?",
        "retrieved": [{"filename": "apollo.txt", "page": 2, "text": "Neil Armstrong walked on the Moon."}],
        "shown": shown, "answer": answer,
        "labels": {"content_support": "not_applicable", "citation_validity": "not_applicable",
                   "premise_validity": "valid", "abstention": "not_applicable", "should_flag": None,
                   "detectable": "yes"},
        "contract": {"status": status, "stage": stage, "codes_include": list(include),
                     "codes_exclude": list(exclude)},
    }
    return case


def info(status="supported", stage="post", findings=()):
    return GroundingInfo(status=status, mode="warn", stage=stage,
                         findings=[GroundingFinding(code=c, severity=s, term=t, detail="d") for c, s, t in findings])


# ------------------------------------------------------------------ the frozen dataset

def test_dataset_hash_is_the_frozen_value():
    assert runner.file_sha256(runner.CASES_PATH) == runner.FROZEN_SHA256


def test_dataset_loads_with_unique_ids_and_full_category_coverage():
    cases = runner.load_cases()
    ids = [c["id"] for c in cases]
    assert len(cases) == 46 and len(set(ids)) == 46
    assert {c["category"] for c in cases} == set(runner.CATEGORIES) and len(runner.CATEGORIES) == 18


def test_dataset_is_structurally_valid_and_has_no_open_decisions():
    cases = runner.load_cases()
    assert runner.validate_cases(cases) == []
    assert not [c["id"] for c in cases if "needs_decision" in c]


def test_stored_should_flag_matches_the_labeling_rule():
    for case in runner.load_cases():
        assert case["labels"]["should_flag"] == runner.expected_should_flag(case), case["id"]


def test_altered_dataset_is_refused(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_bytes(open(runner.CASES_PATH, "rb").read().replace(b"Moon", b"Mon", 1))
    with pytest.raises(runner.RunnerError, match="hash"):
        runner.load_cases(str(path), check_hash=True)


def test_hash_ignores_crlf_checkout(tmp_path):
    raw = open(runner.CASES_PATH, "rb").read().replace(b"\r\n", b"\n")
    crlf = tmp_path / "crlf.jsonl"
    crlf.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert runner.file_sha256(str(crlf)) == runner.FROZEN_SHA256


def test_should_flag_rule_cases():
    base = make_case()
    assert runner.expected_should_flag(base) is None                       # empty answer
    flagged = make_case(answer="x")
    flagged["labels"].update(content_support="supported", citation_validity="valid", premise_validity="valid")
    assert runner.expected_should_flag(flagged) is False
    flagged["labels"]["premise_validity"] = "invalid"
    assert runner.expected_should_flag(flagged) is True
    flagged["labels"].update(premise_validity="valid", citation_validity="out_of_range")
    assert runner.expected_should_flag(flagged) is True
    flagged["labels"].update(citation_validity="valid", content_support="contradicted")
    assert runner.expected_should_flag(flagged) is True
    flagged["labels"]["abstention"] = "appropriate"
    assert runner.expected_should_flag(flagged) is None                    # abstention is a separate diagnostic
    no_evidence = make_case(answer="x")
    no_evidence["retrieved"] = []
    no_evidence["shown"] = 0
    assert runner.expected_should_flag(no_evidence) is None


def test_validate_cases_reports_structural_problems():
    good = make_case("a")
    dup = make_case("a")
    bad_shown = make_case("b", shown=5)
    bad_flag = make_case("c", answer="x")
    bad_flag["labels"].update(content_support="contradicted", should_flag=False)
    bad_cat = make_case("d", category="nope")
    pending = make_case("e")
    pending["needs_decision"] = True
    missing = {"id": "f"}
    problems = " | ".join(runner.validate_cases([good, dup, bad_shown, bad_flag, bad_cat, pending, missing]))
    for fragment in ("a: duplicate id", "b: shown must be", "c: should_flag", "d: unknown category",
                     "e: needs_decision", "f: missing keys"):
        assert fragment in problems


# ------------------------------------------------------------------ chunk conversion

def test_chunk_conversion_nests_metadata_and_keeps_text():
    flat = {"filename": "apollo.txt", "page": 2, "text": "Some text."}
    assert runner.to_adapter_chunk(flat) == {"text": "Some text.", "metadata": {"filename": "apollo.txt", "page": 2}}
    assert runner.to_adapter_chunk({"filename": "a.txt", "page": None, "text": ""})["metadata"]["page"] is None


def test_converted_chunks_carry_filename_and_page_but_flat_chunks_do_not():
    flat = [{"filename": "apollo.txt", "page": 2, "text": "Armstrong walked."}]
    converted = [runner.to_adapter_chunk(c) for c in flat]
    assert evidence_references(converted) == ["apollo.txt", "Page 2"]
    assert evidence_texts(converted) == ["Armstrong walked."]
    # The trap the conversion avoids: a flat chunk silently loses its filename and page, so a
    # reference to them in an answer would no longer be masked.
    assert evidence_references(flat) == []


def test_every_dataset_chunk_converts_to_the_adapter_shape():
    for case in runner.load_cases():
        for chunk in case["retrieved"]:
            converted = runner.to_adapter_chunk(chunk)
            assert set(converted) == {"text", "metadata"} and set(converted["metadata"]) == {"filename", "page"}
            assert converted["text"] == chunk["text"]


# ------------------------------------------------------------------ include / exclude semantics

def view(findings, status="warning", stage="post"):
    return {"status": status, "stage": stage, "findings": sorted((c, "warning", t, "d") for c, t in findings)}


def contract(include=(), exclude=(), status="warning", stage="post"):
    return {"status": status, "stage": stage, "codes_include": list(include), "codes_exclude": list(exclude)}


def test_code_term_include_needs_the_exact_finding():
    actual = view([("answer_term_absent", "mars")])
    assert runner.compare(contract(["answer_term_absent:mars"]), actual) == []
    assert runner.compare(contract(["answer_term_absent:moon"]), actual) == ["missing finding: answer_term_absent:moon"]


def test_bare_code_include_accepts_any_term():
    actual = view([("answer_term_absent", "7")])
    assert runner.compare(contract(["answer_term_absent"]), actual) == []
    assert runner.compare(contract(["citation_missing"]), actual) == ["missing finding: citation_missing"]


def test_bare_code_exclude_forbids_every_term_and_code_term_only_that_term():
    actual = view([("citation_misattributed", "pep"), ("citation_misattributed", "79")])
    assert runner.compare(contract(exclude=["citation_misattributed"]), actual) == \
        ["forbidden finding present: citation_misattributed"]
    assert runner.compare(contract(exclude=["citation_misattributed:8"]), actual) == []
    assert runner.compare(contract(exclude=["citation_misattributed:pep"]), actual) == \
        ["forbidden finding present: citation_misattributed:pep"]


def test_code_term_include_is_not_satisfied_by_a_different_term_of_the_same_code():
    actual = view([("answer_term_absent", "moon")])
    assert runner.compare(contract(["answer_term_absent:mars"]), actual)


def test_informational_findings_are_ignored_both_ways():
    actual = view([("premise_terms_present", None), ("answer_terms_present", None)], status="supported")
    assert runner.compare(contract(status="supported", exclude=["premise_terms_present"]), actual) == []
    assert runner.compare(contract(["answer_terms_present"], status="supported"), actual) == \
        ["missing finding: answer_terms_present"]


def test_status_and_stage_mismatches_are_reported():
    actual = view([], status="supported", stage="pre")
    assert runner.compare(contract(status="rejected", stage="post"), actual) == [
        "status: expected rejected, got supported", "stage: expected post, got pre"]


def test_finding_order_does_not_matter():
    a = view([("answer_term_absent", "b"), ("citation_missing", None), ("answer_term_absent", "a")])
    b = view([("citation_missing", None), ("answer_term_absent", "a"), ("answer_term_absent", "b")])
    inc = ["answer_term_absent:a", "answer_term_absent:b", "citation_missing"]
    assert runner.compare(contract(inc), a) == runner.compare(contract(inc), b) == []


# ------------------------------------------------------------------ running through the adapter

def test_run_case_passes_the_documented_empty_answer_behaviour():
    case = make_case()
    actual = runner.run_case(case)
    assert actual["status"] == "not_checked" and actual["stage"] == "post"
    assert runner.compare(case["contract"], actual) == []


def test_shown_limits_the_evidence_given_to_the_answer_check(monkeypatch):
    seen = {}

    def fake(mode, question, retrieved, shown, answer):
        seen.update(mode=mode, retrieved=retrieved, shown=shown)
        return info("not_checked", "post", [("empty_answer", "info", None)])

    monkeypatch.setattr(runner.grounding_adapter, "build_grounding_info", fake)
    case = make_case(shown=1)
    case["retrieved"].append({"filename": "b.txt", "page": None, "text": "Other."})
    runner.run_case(case)
    assert seen["mode"] == "warn" and len(seen["retrieved"]) == 2 and len(seen["shown"]) == 1
    assert seen["retrieved"][0] == {"text": "Neil Armstrong walked on the Moon.",
                                    "metadata": {"filename": "apollo.txt", "page": 2}}
    assert seen["shown"][0] is seen["retrieved"][0] or seen["shown"][0] == seen["retrieved"][0]


def test_evaluate_cases_reports_mismatches_without_altering_cases():
    good = make_case("t-ok")
    bad = make_case("t-bad", status="rejected", include=("answer_term_absent:mars",))
    before = copy.deepcopy([good, bad])
    report = runner.evaluate_cases([good, bad])
    assert [good, bad] == before
    assert report["cases"] == 2 and report["passed"] == 1 and report["mismatched_ids"] == ["t-bad"]
    assert report["nondeterministic_ids"] == []
    assert report["by_category"]["empty_or_no_evidence"] == {"cases": 2, "mismatched": 1}
    text = runner.render_text(report, "test")
    assert "PASS  t-ok" in text and "FAIL  t-bad" in text and "frozen and are never modified" in text


# ------------------------------------------------------------------ determinism and errors

def test_identical_outputs_are_deterministic_and_latency_is_ignored(monkeypatch):
    calls = {"n": 0}

    def fake(*args):
        calls["n"] += 1
        out = info("not_checked", "post", [("empty_answer", "info", None)])
        out.latency_ms = float(calls["n"])  # differs per call; must not matter
        return out

    monkeypatch.setattr(runner.grounding_adapter, "build_grounding_info", fake)
    assert runner.evaluate_cases([make_case()])["nondeterministic_ids"] == []


def test_differing_outputs_are_reported_as_nondeterministic(monkeypatch):
    calls = {"n": 0}

    def fake(*args):
        calls["n"] += 1
        return info("supported" if calls["n"] % 2 else "warning", "post")

    monkeypatch.setattr(runner.grounding_adapter, "build_grounding_info", fake)
    assert runner.evaluate_cases([make_case()])["nondeterministic_ids"] == ["t-1"]


@pytest.mark.parametrize("behaviour", ["none", "raises", "grounding_error", "input_too_large"])
def test_adapter_failures_are_runner_errors_not_mismatches(monkeypatch, behaviour):
    def fake(*args):
        if behaviour == "none":
            return None
        if behaviour == "raises":
            raise RuntimeError("boom")
        return info("not_checked", None, [(behaviour, "info", None)])

    monkeypatch.setattr(runner.grounding_adapter, "build_grounding_info", fake)
    with pytest.raises(runner.RunnerError):
        runner.run_case(make_case())
    with pytest.raises(runner.RunnerError):
        runner.evaluate_cases([make_case()])


def test_real_adapter_runs_twice_with_identical_contract_output():
    case = make_case()
    assert runner.run_case(case) == runner.run_case(case)


# ------------------------------------------------------------------ command line

def write_cases(path, cases):
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return str(path)


def test_main_exit_codes_and_json_output(tmp_path, capsys):
    ok = write_cases(tmp_path / "ok.jsonl", [make_case("t-ok")])
    assert runner.main(["--cases", ok]) == 0
    assert "custom file: frozen-hash check skipped" in capsys.readouterr().out

    mismatch = write_cases(tmp_path / "bad.jsonl", [make_case("t-bad", status="rejected")])
    assert runner.main(["--cases", mismatch, "--json"]) == 1
    out = capsys.readouterr().out
    data = json.loads(out)                      # stdout is pure JSON
    assert data["mismatched_ids"] == ["t-bad"] and data["frozen_hash_verified"] is False

    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json}\n", encoding="utf-8")
    assert runner.main(["--cases", str(broken)]) == 2
    assert "RUNNER ERROR" in capsys.readouterr().err


def test_main_returns_error_code_for_adapter_failure_and_nondeterminism(tmp_path, monkeypatch, capsys):
    path = write_cases(tmp_path / "c.jsonl", [make_case()])
    monkeypatch.setattr(runner.grounding_adapter, "build_grounding_info",
                        lambda *a: info("not_checked", None, [("grounding_error", "info", None)]))
    assert runner.main(["--cases", path]) == 2
    capsys.readouterr()
    calls = {"n": 0}

    def flip(*a):
        calls["n"] += 1
        return info("not_checked" if calls["n"] % 2 else "warning", "post", [("empty_answer", "info", None)])

    monkeypatch.setattr(runner.grounding_adapter, "build_grounding_info", flip)
    assert runner.main(["--cases", path]) == 2
