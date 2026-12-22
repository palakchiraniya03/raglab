"""Tests for the minimal M4 metrics script (development split only; the test split is never run)."""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(os.path.dirname(HERE), "evaluation", "grounding", "metrics_m3.py")
spec = importlib.util.spec_from_file_location("grounding_metrics_m3_test", SCRIPT)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)

DOCS = all(os.path.isfile(os.path.join(metrics.m3.DOCS_DIR, f)) for f in
           ("rfc8259.txt", "rfc7519.txt", "rfc6902.txt", "pep-0008.txt"))


def test_wilson_interval_known_values():
    lo, hi = metrics.wilson(50, 100)
    assert round(lo, 3) == 0.404 and round(hi, 3) == 0.596
    assert metrics.wilson(0, 0) is None
    lo, hi = metrics.wilson(10, 10)
    assert hi == 1.0 and 0.7 < lo < 0.75
    assert metrics.rate(0, 0)["value"] is None


def test_confusion_counts_and_rates():
    c = metrics.confusion([(True, True), (True, False), (False, True), (False, False), (False, False)])
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (1, 1, 1, 2)
    assert c["precision"]["k"] == 1 and c["precision"]["n"] == 2
    assert c["specificity"]["value"] == pytest.approx(2 / 3)


def test_blex_flags_only_absent_content_words():
    case = {"shown": 1, "retrieved": [{"text": "The media type for JSON text is application/json."}, {"text": "xml"}],
            "answer": "The media type is application/json. [Source 1]"}
    assert metrics.blex_flag(case) is False
    case["answer"] = "The media type is xml. [Source 1]"      # present only in a chunk that was not shown
    assert metrics.blex_flag(case) is True


def test_test_split_is_refused(capsys):
    assert metrics.main(["--split", "test"]) == 2
    assert "reserved" in capsys.readouterr().err


@pytest.mark.skipif(not DOCS, reason="benchmark documents are not available locally")
def test_dev_report_is_consistent_and_deterministic():
    cases = metrics.m3.load_split("dev")
    first = metrics.evaluate(cases)
    assert first == metrics.evaluate(cases)
    for name, c in first["headline"].items():
        assert c["tp"] + c["fn"] == first["truth_flag_rate"]["k"]
        assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == first["headline_cases"]
    assert first["scored"] + first["no_truth_flag"]["n"] == first["cases"]
