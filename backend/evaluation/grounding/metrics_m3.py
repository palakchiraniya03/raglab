"""Minimal M4: how often does the grounding checker's flag agree with the truth label? (development split)

For every M3 case with a truth ``should_flag`` the checker is run through the EXISTING adapter and its
output is turned into a flag two ways: ``warning-or-worse`` (status warning or rejected) and ``rejected-only``.
Both are compared with ``labels.should_flag``. A naive lexical baseline (``B-lex``) is reported next to it.
Everything uses Wilson 95% intervals. Cases with ``label_status`` ``ambiguous`` are excluded from the headline
numbers and reported separately (they are included in a sensitivity line). Cases whose truth ``should_flag`` is
``null`` (abstentions, empty answers) are reported in a status table, not in precision/recall.

What this does and does not show
--------------------------------
It measures agreement with the truth labels on this hand-built, author-written development set. It is not a
claim about real model answers, and the sample is small. It never edits a label and never tunes the checker.

The held-out test split is NOT run here. ``--split test`` is refused (it is reserved for M6).

Usage (from backend/):
    python -I -X utf8 evaluation/grounding/metrics_m3.py            # text report
    python -I -X utf8 evaluation/grounding/metrics_m3.py --json     # JSON on stdout only
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m3 = _load("grounding_m3_dataset_for_metrics", "m3_dataset.py")
runner = _load("grounding_run_contract_for_metrics", "run_contract.py")

Z95 = 1.96


def wilson(successes: int, n: int, z: float = Z95) -> Optional[Tuple[float, float]]:
    """Wilson score interval for a proportion; None when n == 0."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(successes: int, n: int) -> Dict[str, Any]:
    interval = wilson(successes, n)
    return {"k": successes, "n": n, "value": (successes / n) if n else None,
            "ci95": list(interval) if interval else None}


# ------------------------------------------------------------------ B-lex baseline

STOPWORDS = frozenset("""a about above after again all also am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers him his how i if in into is it its
just me more most my no nor not now of off on once only or other our out over own same she should so some such than that the their them
then there these they this those through to too under until up very was we were what when where which while who whom why will with would
you your answer question source sources document documents context according provide mention mentioned information""".split())


def lex_tokens(text: str) -> List[str]:
    text = unicodedata.normalize("NFKC", re.sub(r"\[Sources?[^\]]*\]", " ", text)).lower()
    out = []
    for tok in re.findall(r"\w+", text):
        if len(tok) > 3 and tok.endswith("s"):
            tok = tok[:-1]
        out.append(tok)
    return out


def blex_flag(case: Dict[str, Any]) -> bool:
    """Flag when any content word of the answer is absent from the shown evidence (no citation logic)."""
    shown = case["retrieved"][:case["shown"]]
    evidence = set()
    for chunk in shown:
        evidence.update(lex_tokens(chunk["text"]))
    content = [t for t in lex_tokens(case["answer"]) if t not in STOPWORDS]
    return any(t not in evidence for t in content)


# ------------------------------------------------------------------ run

def confusion(rows: Sequence[Tuple[bool, bool]]) -> Dict[str, Any]:
    """rows = (truth_flag, predicted_flag)."""
    tp = sum(1 for t, p in rows if t and p)
    fp = sum(1 for t, p in rows if not t and p)
    fn = sum(1 for t, p in rows if t and not p)
    tn = sum(1 for t, p in rows if not t and not p)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn), "specificity": rate(tn, tn + fp)}


def evaluate(cases: Sequence[Dict[str, Any]], docs_dir: str = m3.DOCS_DIR) -> Dict[str, Any]:
    results = []
    for case in cases:
        flat = m3.materialize(case, docs_dir)
        actual = runner.run_case(flat)
        results.append({"id": case["id"], "category": case["category"], "status": actual["status"],
                        "truth": case["labels"]["should_flag"], "ambiguous": case["label_status"] == "ambiguous",
                        "blex": blex_flag(flat), "abstention": case["labels"]["abstention"],
                        "detectable": case["labels"]["detectable"]})
    scored = [r for r in results if r["truth"] is not None]
    firm = [r for r in scored if not r["ambiguous"]]
    pred = {"checker_warning_or_worse": lambda r: r["status"] in ("warning", "rejected"),
            "checker_rejected_only": lambda r: r["status"] == "rejected",
            "b_lex": lambda r: r["blex"]}
    headline = {name: confusion([(r["truth"], f(r)) for r in firm]) for name, f in pred.items()}
    sensitivity = {name: confusion([(r["truth"], f(r)) for r in scored]) for name, f in pred.items()}
    by_cat: Dict[str, Dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in firm}):
        rows = [r for r in firm if r["category"] == cat]
        by_cat[cat] = {"n": len(rows), "truth_flag": sum(1 for r in rows if r["truth"]),
                       "checker_agrees": rate(sum(1 for r in rows if pred["checker_warning_or_worse"](r) == r["truth"]), len(rows)),
                       "blex_agrees": rate(sum(1 for r in rows if r["blex"] == r["truth"]), len(rows))}
    unscored = [r for r in results if r["truth"] is None]
    return {
        "cases": len(results), "scored": len(scored), "headline_cases": len(firm),
        "ambiguous_excluded": [r["id"] for r in scored if r["ambiguous"]],
        "truth_flag_rate": rate(sum(1 for r in firm if r["truth"]), len(firm)),
        "headline": headline, "sensitivity_including_ambiguous": sensitivity, "by_category": by_cat,
        "no_truth_flag": {"n": len(unscored), "status_counts": dict(Counter(r["status"] for r in unscored)),
                          "abstention_labels": dict(Counter(r["abstention"] for r in unscored))},
        "status_counts_scored": dict(Counter(r["status"] for r in scored)),
        "errors_listed": {"false_negatives_checker": [r["id"] for r in firm if r["truth"] and r["status"] not in ("warning", "rejected")],
                          "false_positives_checker": [r["id"] for r in firm if not r["truth"] and r["status"] in ("warning", "rejected")]},
    }


def _fmt(r: Dict[str, Any]) -> str:
    if r["value"] is None:
        return "n/a"
    lo, hi = r["ci95"]
    return f"{r['value']:.2f} ({r['k']}/{r['n']}, 95% CI {lo:.2f}-{hi:.2f})"


def render(report: Dict[str, Any], split: str, dataset_sha: str) -> str:
    out = [f"M4 minimal metrics, {split} split ({report['cases']} cases, dataset SHA-256 {dataset_sha[:16]}...)",
           f"Scored (truth should_flag known): {report['scored']}; headline excludes {len(report['ambiguous_excluded'])} ambiguous "
           f"({', '.join(report['ambiguous_excluded']) or 'none'}) -> {report['headline_cases']} cases.",
           f"Truth flag rate: {_fmt(report['truth_flag_rate'])}", ""]
    for title, block in (("HEADLINE (non-ambiguous)", report["headline"]), ("SENSITIVITY (ambiguous included)", report["sensitivity_including_ambiguous"])):
        out.append(title)
        for name, c in block.items():
            out.append(f"  {name:26s} TP {c['tp']:3d} FP {c['fp']:3d} FN {c['fn']:3d} TN {c['tn']:3d}")
            out.append(f"    precision {_fmt(c['precision'])}   recall {_fmt(c['recall'])}   specificity {_fmt(c['specificity'])}")
        out.append("")
    out.append("Agreement with truth by category (checker warning-or-worse / B-lex):")
    for cat, c in report["by_category"].items():
        out.append(f"  {cat:24s} n={c['n']:3d} flagged-truth={c['truth_flag']:3d}  checker {_fmt(c['checker_agrees'])}  blex {_fmt(c['blex_agrees'])}")
    out += ["", f"Cases without a truth flag (abstentions/empty): {report['no_truth_flag']['n']}; checker status {report['no_truth_flag']['status_counts']}",
            f"Checker false negatives: {report['errors_listed']['false_negatives_checker']}",
            f"Checker false positives: {report['errors_listed']['false_positives_checker']}", "",
            "Caveats: hand-built, author-written development cases; small n and wide intervals; rule-aware cases probe known",
            "failure types and are not a random sample; truth labels are single-author plus an AI blind review. This is",
            "agreement with labels, not a measure of answer correctness. The test split is held out until M6."]
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.split != "dev":
        print("Only the dev split can be scored here; the test split is reserved for the single M6 run.", file=sys.stderr)
        return 2
    path = m3.SPLIT_FILES["dev"]
    dataset_sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    try:
        report = evaluate(m3.load_split("dev"))
    except (runner.RunnerError, m3.DocsUnavailable, m3.SourceMismatch) as exc:
        print(f"RUNNER ERROR: {exc}", file=sys.stderr)
        return 2
    report["dataset_sha256"] = dataset_sha
    print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else render(report, "dev", dataset_sha))
    return 0


if __name__ == "__main__":
    sys.exit(main())
