"""Contract runner for the frozen grounding seed cases (Stage C, M2).

Runs every case in ``cases_seed.jsonl`` through the EXISTING grounding adapter
(``build_grounding_info``) and reports where the checker's output differs from the case's
``contract`` (status, stage, ``codes_include``, ``codes_exclude``) as defined in LABELING.md.

It evaluates; it never edits. Labels are frozen: the runner does not rewrite them, does not
suggest corrections, and a mismatch is only reported. No model, network or database is used.

Usage (from backend/):
    python evaluation/grounding/run_contract.py            # text report
    python evaluation/grounding/run_contract.py --json     # JSON on stdout only
    python evaluation/grounding/run_contract.py --cases other.jsonl   # skips the frozen-hash check

Exit codes: 0 every contract matched; 1 at least one mismatch; 2 the run itself failed (bad or
altered dataset, adapter error, ``grounding_error``, non-deterministic output).
"""
import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services import grounding_adapter  # noqa: E402

CASES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases_seed.jsonl")
FROZEN_SHA256 = "09f4387a06d8a5f03daa49efdd5e5c66b4be22468860def3821467467f08b3cb"

# Informational findings never take part in a contract comparison (LABELING.md section 6).
INFO_CODES = frozenset({"premise_terms_present", "answer_terms_present"})
# Findings that mean the run, not the checker's verdict, went wrong.
RUNNER_ERROR_CODES = frozenset({"grounding_error", "input_too_large"})

# "contract" is optional (M3): a case without one is run and checked for determinism but not compared.
REQUIRED_KEYS = ("id", "category", "rule_ids", "question", "retrieved", "shown", "answer", "labels")
LABEL_KEYS = ("content_support", "citation_validity", "premise_validity", "abstention", "should_flag", "detectable")
CONTRACT_KEYS = ("status", "stage", "codes_include", "codes_exclude")
CATEGORIES = frozenset({
    "supported_faithful", "unsupported_term", "lowercase_fabrication", "contradiction", "negation",
    "partially_supported", "premise_invalid", "false_premise_no_anchors", "citation_missing",
    "citation_misattributed", "citation_out_of_range", "abstention", "empty_or_no_evidence",
    "number_date", "alias_paraphrase", "metadata_reference", "multi_document", "evidence_not_shown"})
_FLAG_CONTENT = ("partially_supported", "unsupported", "contradicted")
_FLAG_CITATION = ("missing", "missing_for_some_claims", "misattributed", "out_of_range")


class RunnerError(Exception):
    """The run itself failed (not a contract mismatch)."""


# ------------------------------------------------------------------ dataset

def file_sha256(path: str) -> str:
    """SHA-256 of the file with CRLF folded to LF, so a Windows checkout (autocrlf) hashes the same."""
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read().replace(b"\r\n", b"\n")).hexdigest()


def expected_should_flag(case: Dict[str, Any]) -> Optional[bool]:
    """LABELING.md section 3: None for abstention, empty answer or no evidence; else the flag rule."""
    labels = case["labels"]
    if labels["abstention"] != "not_applicable" or not (case["answer"] or "").strip() or not case["retrieved"]:
        return None
    return (labels["content_support"] in _FLAG_CONTENT
            or labels["citation_validity"] in _FLAG_CITATION
            or labels["premise_validity"] == "invalid")


def validate_cases(cases: Sequence[Dict[str, Any]]) -> List[str]:
    """Structural problems of a case list (empty list = fine). Does not run the checker."""
    problems: List[str] = []
    seen: Set[str] = set()
    for position, case in enumerate(cases, 1):
        cid = case.get("id", f"<line {position}>") if isinstance(case, dict) else f"<line {position}>"
        if not isinstance(case, dict):
            problems.append(f"{cid}: not an object")
            continue
        missing = [k for k in REQUIRED_KEYS if k not in case]
        if missing:
            problems.append(f"{cid}: missing keys {missing}")
            continue
        if cid in seen:
            problems.append(f"{cid}: duplicate id")
        seen.add(cid)
        if case["category"] not in CATEGORIES:
            problems.append(f"{cid}: unknown category {case['category']!r}")
        if not isinstance(case["retrieved"], list) or not all(
                isinstance(c, dict) and "text" in c for c in case["retrieved"]):
            problems.append(f"{cid}: retrieved must be a list of flat chunks with 'text'")
            continue
        if not isinstance(case["shown"], int) or not 0 <= case["shown"] <= len(case["retrieved"]):
            problems.append(f"{cid}: shown must be an int in 0..len(retrieved)")
        missing = [k for k in LABEL_KEYS if k not in case["labels"]]
        if missing:
            problems.append(f"{cid}: labels missing {missing}")
        else:
            if case["labels"]["should_flag"] != expected_should_flag(case):
                problems.append(f"{cid}: should_flag does not match the LABELING.md rule")
        if "contract" in case:
            missing = [k for k in CONTRACT_KEYS if k not in case["contract"]]
            if missing:
                problems.append(f"{cid}: contract missing {missing}")
            elif case["contract"]["status"] not in ("not_checked", "supported", "warning", "rejected") \
                    or case["contract"]["stage"] not in ("pre", "post"):
                problems.append(f"{cid}: invalid contract status/stage")
        if case.get("needs_decision"):
            problems.append(f"{cid}: needs_decision is still set")
    return problems


def load_cases(path: str = CASES_PATH, check_hash: Optional[bool] = None) -> List[Dict[str, Any]]:
    """Load and validate the cases. The frozen hash is enforced for the default file only."""
    if check_hash is None:
        check_hash = os.path.abspath(path) == os.path.abspath(CASES_PATH)
    if check_hash:
        actual = file_sha256(path)
        if actual != FROZEN_SHA256:
            raise RunnerError(f"cases file hash {actual} differs from the frozen {FROZEN_SHA256}")
    cases: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RunnerError(f"line {number}: invalid JSON ({exc})") from exc
    problems = validate_cases(cases)
    if problems:
        raise RunnerError("invalid dataset: " + "; ".join(problems))
    return cases


# ------------------------------------------------------------------ running

def to_adapter_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Flat case chunk -> the shape the adapter reads: text plus nested metadata."""
    return {"text": chunk["text"], "metadata": {"filename": chunk.get("filename"), "page": chunk.get("page")}}


def _term_key(code: str, term: Optional[str]) -> str:
    return f"{code}:{term}" if term else code


def run_case(case: Dict[str, Any]) -> Dict[str, Any]:
    """Run one case through the adapter and return its comparable (non-latency) output."""
    retrieved = [to_adapter_chunk(c) for c in case["retrieved"]]
    shown = retrieved[:case["shown"]]
    try:
        info = grounding_adapter.build_grounding_info("warn", case["question"], retrieved, shown, case["answer"])
    except Exception as exc:  # the adapter should never raise; if it does the run is invalid
        raise RunnerError(f"{case['id']}: adapter raised {type(exc).__name__}: {exc}") from exc
    if info is None:
        raise RunnerError(f"{case['id']}: adapter returned None")
    bad = [f.code for f in info.findings if f.code in RUNNER_ERROR_CODES]
    if bad:
        raise RunnerError(f"{case['id']}: adapter reported {bad[0]}")
    return {
        "status": info.status,
        "stage": info.stage,
        "findings": sorted((f.code, f.severity, f.term, f.detail) for f in info.findings),
        "cited_sources": list(info.cited_sources),
        "invalid_citations": list(info.invalid_citations),
        "abstained": info.abstained,
    }


def contract_view(actual: Dict[str, Any]) -> Tuple[str, str, Set[str], Set[str]]:
    """(status, stage, {'code' / 'code:term'} keys, {codes}) without informational findings."""
    keys: Set[str] = set()
    codes: Set[str] = set()
    for code, _severity, term, _detail in actual["findings"]:
        if code in INFO_CODES:
            continue
        keys.add(_term_key(code, term))
        codes.add(code)
    return actual["status"], actual["stage"], keys, codes


def _satisfied(entry: str, keys: Set[str], codes: Set[str]) -> bool:
    """A bare code is satisfied by any finding with that code; 'code:term' needs that exact finding."""
    return entry in keys if ":" in entry else entry in codes


def compare(contract: Dict[str, Any], actual: Dict[str, Any]) -> List[str]:
    """Mismatch descriptions (empty = contract holds)."""
    status, stage, keys, codes = contract_view(actual)
    out: List[str] = []
    if status != contract["status"]:
        out.append(f"status: expected {contract['status']}, got {status}")
    if stage != contract["stage"]:
        out.append(f"stage: expected {contract['stage']}, got {stage}")
    for entry in contract["codes_include"]:
        if not _satisfied(entry, keys, codes):
            out.append(f"missing finding: {entry}")
    for entry in contract["codes_exclude"]:
        if _satisfied(entry, keys, codes):
            out.append(f"forbidden finding present: {entry}")
    return out


def evaluate_cases(cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Run each case twice; report mismatches and determinism. Raises RunnerError on run failures."""
    results: List[Dict[str, Any]] = []
    for case in cases:
        first = run_case(case)
        second = run_case(case)
        deterministic = first == second
        has_contract = "contract" in case
        mismatches = compare(case["contract"], first) if has_contract else []
        results.append({
            "id": case["id"], "category": case["category"],
            "passed": (not mismatches) if has_contract else None,   # None: no contract to compare
            "deterministic": deterministic, "mismatches": mismatches,
            "actual": {"status": first["status"], "stage": first["stage"],
                       "findings": sorted(_term_key(c, t) for c, _s, t, _d in first["findings"]
                                          if c not in INFO_CODES)},
        })
    failed = [r for r in results if r["passed"] is False]
    no_contract = [r["id"] for r in results if r["passed"] is None]
    nondeterministic = [r["id"] for r in results if not r["deterministic"]]
    by_category: Dict[str, Dict[str, int]] = {}
    for r in results:
        bucket = by_category.setdefault(r["category"], {"cases": 0, "mismatched": 0})
        bucket["cases"] += 1
        bucket["mismatched"] += 1 if r["passed"] is False else 0
    return {
        "cases": len(results), "passed": len(results) - len(failed) - len(no_contract), "mismatched": len(failed),
        "no_contract": len(no_contract), "no_contract_ids": no_contract,
        "mismatched_ids": [r["id"] for r in failed], "nondeterministic_ids": nondeterministic,
        "by_category": dict(sorted(by_category.items())), "results": results,
    }


def render_text(report: Dict[str, Any], hash_note: str) -> str:
    lines = [f"Grounding contract run: {report['cases']} cases ({hash_note})", ""]
    for r in report["results"]:
        if r["passed"] is None:
            lines.append(f"SKIP  {r['id']}  (no contract; run and determinism checked only)")
        elif r["passed"]:
            lines.append(f"PASS  {r['id']}")
        else:
            lines.append(f"FAIL  {r['id']}  [{r['category']}]")
            for m in r["mismatches"]:
                lines.append(f"        - {m}")
            lines.append(f"        actual: {r['actual']['status']}/{r['actual']['stage']} "
                         f"{', '.join(r['actual']['findings']) or '(no non-info findings)'}")
    compared = report["cases"] - report["no_contract"]
    lines += ["", f"Passed: {report['passed']}/{compared}   Mismatched: {report['mismatched']}"
              + (f"   Without contract (not compared): {report['no_contract']}" if report["no_contract"] else "")]
    if report["mismatched_ids"]:
        lines.append("Mismatched ids: " + ", ".join(report["mismatched_ids"]))
    lines.append("Determinism (two runs per case, latency excluded): "
                 + ("identical" if not report["nondeterministic_ids"]
                    else "DIFFERENT for " + ", ".join(report["nondeterministic_ids"])))
    lines.append("Mismatches are reported only; the labels are frozen and are never modified by this tool.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen grounding seed cases against the adapter.")
    parser.add_argument("--cases", default=CASES_PATH, help="cases file (the frozen-hash check applies to the default only)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON on stdout only")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    default_file = os.path.abspath(args.cases) == os.path.abspath(CASES_PATH)
    try:
        cases = load_cases(args.cases)
        report = evaluate_cases(cases)
    except RunnerError as exc:
        print(f"RUNNER ERROR: {exc}", file=sys.stderr)
        return 2
    if report["nondeterministic_ids"]:
        report["error"] = "non-deterministic contract output"
    hash_note = "frozen SHA-256 verified" if default_file else "custom file: frozen-hash check skipped"
    report["dataset_sha256"] = file_sha256(args.cases)
    report["frozen_hash_verified"] = default_file
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_text(report, hash_note))
        print(f"Dataset SHA-256: {report['dataset_sha256']}")
    if report["nondeterministic_ids"]:
        return 2
    return 1 if report["mismatched"] else 0


if __name__ == "__main__":
    sys.exit(main())
