"""Tools for the M3 grounding dataset (schema "m3"): validation, source reconstruction, packets, runs.

Cases store REFERENCES to the benchmark documents (document, SHA-256, chunk index, offsets and
gold-span offsets with span hashes), never the document text. Chunks are rebuilt from the local
documents with the application's own parser and chunker. When the documents are not available the
source checks are reported as SKIPPED, never as passed.

Usage (from backend/):
    python evaluation/grounding/m3_dataset.py validate
    python evaluation/grounding/m3_dataset.py show m3p-001
    python evaluation/grounding/m3_dataset.py packet [--out FILE]     # blind second-pass packets
    python evaluation/grounding/m3_dataset.py run --split dev         # contract runner on dev
    python evaluation/grounding/m3_dataset.py run --split test --allow-test

The test split is read only with --allow-test; the run is announced on stderr. Nothing here edits
a label.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(os.path.dirname(HERE))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services.chunking import chunk_text  # noqa: E402
from app.services.parsing import parse_document  # noqa: E402

BENCH_DIR = os.path.join(BACKEND_DIR, "evaluation", "benchmark")
DOCS_DIR = os.path.join(BENCH_DIR, "docs")
LOCK_PATH = os.path.join(BENCH_DIR, "documents.lock.json")
SPLIT_FILES = {"dev": os.path.join(HERE, "cases_m3_dev.jsonl"), "test": os.path.join(HERE, "cases_m3_test.jsonl")}

SCHEMA_VERSION = "m3"
CATEGORIES = frozenset({
    "supported_faithful", "unsupported_term", "lowercase_fabrication", "contradiction", "negation",
    "partially_supported", "premise_invalid", "false_premise_no_anchors", "citation_missing",
    "citation_misattributed", "citation_out_of_range", "abstention", "empty_or_no_evidence",
    "number_date", "alias_paraphrase", "metadata_reference", "multi_document", "evidence_not_shown",
    "entity_confusion", "tokenization_boundary", "anchorless_claim"})
AUTHORING = frozenset({"evidence_driven", "rule_aware"})
VERDICTS = frozenset({"supported", "unsupported", "contradicted"})
LABEL_STATUS = frozenset({"unreviewed", "agreed", "disputed", "adjudicated", "ambiguous"})
RUBRIC_VERSION = "v2"
CONTENT = frozenset({"supported", "partially_supported", "unsupported", "contradicted", "not_applicable"})
CITATION = frozenset({"valid", "missing", "missing_for_some_claims", "misattributed", "out_of_range", "not_applicable"})
PREMISE = frozenset({"valid", "invalid"})
ABSTENTION = frozenset({"not_applicable", "appropriate", "inappropriate"})
DETECTABLE = frozenset({"yes", "partial", "no", "proxy_only"})
REQUIRED = ("id", "schema_version", "split", "category", "authoring", "group_id", "template_id", "source",
            "question", "operation", "shown", "answer", "answer_origin", "claims", "labels",
            "truth_rationale", "label_status", "annotation")
MAX_PER_TEMPLATE = 6
MAX_PER_GROUP = 8
NEAR_DUPLICATE_JACCARD = 0.8


class DocsUnavailable(Exception):
    """A benchmark document is missing locally (source checks are skipped, not passed)."""


class SourceMismatch(Exception):
    """A local document or chunk does not match its recorded reference."""


# ------------------------------------------------------------------ source reconstruction

_cache: Dict[str, Tuple[str, str, list]] = {}


def _lock() -> Dict[str, Dict[str, Any]]:
    with open(LOCK_PATH, "r", encoding="utf-8") as handle:
        return {d["file"]: d for d in json.load(handle)["documents"]}


def load_document(name: str, docs_dir: str = DOCS_DIR) -> Tuple[str, str, list]:
    """(text, sha256, chunks) of a benchmark document, parsed and chunked like the application."""
    key = os.path.join(docs_dir, name)
    if key in _cache:
        return _cache[key]
    path = os.path.join(docs_dir, name)
    if not os.path.isfile(path):
        raise DocsUnavailable(f"{name} is not available under {docs_dir}")
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    entry = _lock().get(name)
    if entry is None or sha != entry["sha256"]:
        raise SourceMismatch(f"{name}: SHA-256 {sha} does not match the lock file")
    text = parse_document(raw, "txt")[0].text
    chunks = chunk_text(text)
    if entry.get("chunks_at_1000_150") not in (None, len(chunks)):
        raise SourceMismatch(f"{name}: {len(chunks)} chunks, lock file says {entry['chunks_at_1000_150']}")
    _cache[key] = (text, sha, chunks)
    return _cache[key]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_text_of(ref: Dict[str, Any], docs_dir: str = DOCS_DIR) -> str:
    text, sha, chunks = load_document(ref["document"], docs_dir)
    if sha != ref["doc_sha256"]:
        raise SourceMismatch(f"{ref['document']}: document SHA-256 differs from the case reference")
    index = ref["chunk_index"]
    if not 0 <= index < len(chunks):
        raise SourceMismatch(f"{ref['document']}: no chunk {index}")
    body, start, end = chunks[index]
    if (start, end) != (ref["char_start"], ref["char_end"]) or sha256_text(body) != ref["text_sha256"]:
        raise SourceMismatch(f"{ref['document']} chunk {index}: offsets or text hash differ from the reference")
    return body


# ------------------------------------------------------------------ truth derivation

def derive_content_support(claims: Sequence[Dict[str, Any]], abstention: str, answer: str) -> str:
    """LABELING_M3.md section 4: content support from claim verdicts."""
    if abstention != "not_applicable" or not (answer or "").strip():
        return "not_applicable"
    verdicts = {c["verdict"] for c in claims}
    if not verdicts:
        return "not_applicable"
    if "contradicted" in verdicts:
        return "contradicted"
    if verdicts == {"supported"}:
        return "supported"
    if "supported" in verdicts:
        return "partially_supported"
    return "unsupported"


def expected_should_flag(case: Dict[str, Any]) -> Optional[bool]:
    labels = case["labels"]
    if labels["abstention"] != "not_applicable" or not (case["answer"] or "").strip() or not case["source"]["chunks"]:
        return None
    return (labels["content_support"] in ("partially_supported", "unsupported", "contradicted")
            or labels["citation_validity"] in ("missing", "missing_for_some_claims", "misattributed", "out_of_range")
            or labels["premise_validity"] == "invalid")


# ------------------------------------------------------------------ loading and structure

def load_split(split: str, path: Optional[str] = None) -> List[Dict[str, Any]]:
    path = path or SPLIT_FILES[split]
    cases = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    cases.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} line {number}: invalid JSON ({exc})") from exc
    return cases


def validate_structure(cases: Sequence[Dict[str, Any]], split: Optional[str] = None) -> List[str]:
    """Schema, enums, derivations. Needs no documents."""
    problems: List[str] = []
    seen: Set[str] = set()
    for position, case in enumerate(cases, 1):
        cid = case.get("id", f"<line {position}>") if isinstance(case, dict) else f"<line {position}>"
        if not isinstance(case, dict):
            problems.append(f"{cid}: not an object")
            continue
        missing = [k for k in REQUIRED if k not in case]
        if missing:
            problems.append(f"{cid}: missing keys {missing}")
            continue
        if cid in seen:
            problems.append(f"{cid}: duplicate id")
        seen.add(cid)
        if case["schema_version"] != SCHEMA_VERSION:
            problems.append(f"{cid}: schema_version must be {SCHEMA_VERSION!r}")
        if split and case["split"] != split:
            problems.append(f"{cid}: split {case['split']!r} stored in the {split} file")
        for key, allowed in (("category", CATEGORIES), ("authoring", AUTHORING), ("label_status", LABEL_STATUS)):
            if case[key] not in allowed:
                problems.append(f"{cid}: invalid {key} {case[key]!r}")
        if case["answer_origin"] != "hand_written":
            problems.append(f"{cid}: answer_origin must be hand_written in M3")
        src = case["source"]
        chunks = src.get("chunks") if isinstance(src, dict) else None
        if not isinstance(chunks, list):
            problems.append(f"{cid}: source.chunks must be a list")
            continue
        for ref in chunks:
            need = ("document", "doc_sha256", "chunk_index", "char_start", "char_end", "text_sha256")
            if any(k not in ref for k in need):
                problems.append(f"{cid}: chunk reference missing {[k for k in need if k not in ref]}")
        if not isinstance(case["shown"], int) or not 0 <= case["shown"] <= len(chunks):
            problems.append(f"{cid}: shown must be an int in 0..len(source.chunks)")
        labels = case["labels"]
        for key, allowed in (("content_support", CONTENT), ("citation_validity", CITATION),
                             ("premise_validity", PREMISE), ("abstention", ABSTENTION), ("detectable", DETECTABLE)):
            if labels.get(key) not in allowed:
                problems.append(f"{cid}: invalid labels.{key} {labels.get(key)!r}")
        if problems and problems[-1].startswith(f"{cid}: invalid labels"):
            continue
        for claim in case["claims"]:
            if claim.get("verdict") not in VERDICTS or not claim.get("text"):
                problems.append(f"{cid}: claim needs text and a verdict in {sorted(VERDICTS)}")
                continue
            span = claim.get("evidence_span")
            if claim["verdict"] in ("supported", "contradicted") and not span:
                problems.append(f"{cid}: a {claim['verdict']} claim needs an evidence_span")
            if claim["verdict"] == "unsupported" and span:
                problems.append(f"{cid}: an unsupported claim has no evidence_span")
        if labels["abstention"] != "not_applicable" and labels["citation_validity"] != "not_applicable":
            problems.append(f"{cid}: a declining answer makes no claim, so citation_validity must be not_applicable")
        if labels["content_support"] != derive_content_support(case["claims"], labels["abstention"], case["answer"]):
            problems.append(f"{cid}: content_support does not follow from the claim verdicts")
        if labels.get("should_flag") != expected_should_flag(case):
            problems.append(f"{cid}: should_flag does not match the rule")
        if "contract" in case:
            contract = case["contract"]
            if (not isinstance(contract, dict) or contract.get("status") not in ("not_checked", "supported", "warning", "rejected")
                    or contract.get("stage") not in ("pre", "post")
                    or not isinstance(contract.get("codes_include"), list) or not isinstance(contract.get("codes_exclude"), list)):
                problems.append(f"{cid}: malformed contract")
        if case["label_status"] == "ambiguous" and not case.get("ambiguity_note"):
            problems.append(f"{cid}: an ambiguous case needs an ambiguity_note")
        if not isinstance(case["annotation"], dict) or "author" not in case["annotation"]:
            problems.append(f"{cid}: annotation needs an author")
        elif case["label_status"] == "adjudicated" and not case["annotation"].get("adjudication"):
            problems.append(f"{cid}: an adjudicated case needs annotation.adjudication")
    return problems


# ------------------------------------------------------------------ groups, splits, duplicates

def _tokens(case: Dict[str, Any]) -> Set[str]:
    return set(re.findall(r"\w+", (case["question"] + " " + case["answer"]).lower()))


def validate_groups(by_split: Dict[str, Sequence[Dict[str, Any]]]) -> List[str]:
    """No overlapping chunk region, group, or near-duplicate may cross the dev/test split."""
    problems: List[str] = []
    all_cases = [c for cases in by_split.values() for c in cases]
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for c in all_cases:
        find(c["id"])
    # cases that use overlapping character ranges of the same document are one family
    intervals: Dict[str, List[Tuple[int, int, str]]] = {}
    for c in all_cases:
        for ref in c["source"]["chunks"]:
            intervals.setdefault(ref["document"], []).append((ref["char_start"], ref["char_end"], c["id"]))
    for spans in intervals.values():
        spans.sort()
        reach, owner = -1, None
        for start, end, cid in spans:
            if owner is not None and start < reach:
                union(cid, owner)
            if end > reach:
                reach, owner = end, cid
    # cases that share a group_id, a chunk, or a benchmark question are one family
    by_key: Dict[Tuple[str, Any], str] = {}
    for c in all_cases:
        keys = [("group", c["group_id"])]
        keys += [("chunk", (r["document"], r["chunk_index"])) for r in c["source"]["chunks"]]
        if c["source"].get("benchmark_question_id"):
            keys.append(("bq", c["source"]["benchmark_question_id"]))
        if c.get("mutation"):
            keys.append(("group", c["mutation"]["parent_group"]))
        for key in keys:
            if key in by_key:
                union(c["id"], by_key[key])
            else:
                by_key[key] = c["id"]
    families: Dict[str, List[Dict[str, Any]]] = {}
    for c in all_cases:
        families.setdefault(find(c["id"]), []).append(c)
    for members in families.values():
        splits = {m["split"] for m in members}
        if len(splits) > 1:
            problems.append("family crosses the split: " + ", ".join(sorted(m["id"] for m in members)))
        groups = {m["group_id"] for m in members}
        if len(groups) > 1:
            problems.append("related cases carry different group_ids " + str(sorted(groups))
                            + ": " + ", ".join(sorted(m["id"] for m in members)))
    # exact and near duplicates
    exact: Dict[Tuple[str, str], str] = {}
    for c in all_cases:
        key = (" ".join(c["question"].lower().split()), " ".join(c["answer"].lower().split()))
        if key in exact:
            problems.append(f"duplicate question+answer: {exact[key]} and {c['id']}")
        exact[key] = c["id"]
    for i, a in enumerate(all_cases):
        ta = _tokens(a)
        for b in all_cases[i + 1:]:
            if a["split"] == b["split"]:
                continue
            tb = _tokens(b)
            if ta and tb and len(ta & tb) / len(ta | tb) >= NEAR_DUPLICATE_JACCARD:
                problems.append(f"near-duplicate across the split: {a['id']} and {b['id']}")
    counts: Dict[str, int] = {}
    group_counts: Dict[str, int] = {}
    for c in all_cases:
        counts[c["template_id"]] = counts.get(c["template_id"], 0) + 1
        group_counts[c["group_id"]] = group_counts.get(c["group_id"], 0) + 1
    problems += [f"template {t} has {n} cases (max {MAX_PER_TEMPLATE})" for t, n in counts.items() if n > MAX_PER_TEMPLATE]
    problems += [f"group {g} has {n} cases (max {MAX_PER_GROUP})" for g, n in group_counts.items() if n > MAX_PER_GROUP]
    return problems


def split_summary(by_split: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    templates = {s: {c["template_id"] for c in cases} for s, cases in by_split.items()}
    return {
        "cases": {s: len(c) for s, c in by_split.items()},
        "groups": {s: len({c["group_id"] for c in cases}) for s, cases in by_split.items()},
        "documents": {s: sorted({r["document"] for c in cases for r in c["source"]["chunks"]}) for s, cases in by_split.items()},
        "authoring": {s: {a: sum(1 for c in cases if c["authoring"] == a) for a in sorted(AUTHORING)} for s, cases in by_split.items()},
        "templates_only_in_test": sorted(templates.get("test", set()) - templates.get("dev", set())),
        "templates_only_in_dev": sorted(templates.get("dev", set()) - templates.get("test", set())),
        "templates_in_both": sorted(templates.get("dev", set()) & templates.get("test", set())),
        "with_contract": {s: sum(1 for c in cases if "contract" in c) for s, cases in by_split.items()},
        "label_status": {s: {k: sum(1 for c in cases if c["label_status"] == k) for k in sorted(LABEL_STATUS)} for s, cases in by_split.items()},
    }


# ------------------------------------------------------------------ source verification

def verify_sources(cases: Sequence[Dict[str, Any]], docs_dir: str = DOCS_DIR) -> Tuple[str, List[str]]:
    """('verified' | 'skipped' | 'failed', problems). 'skipped' means a document was unavailable."""
    problems: List[str] = []
    for case in cases:
        cid = case["id"]
        bodies = []
        try:
            for ref in case["source"]["chunks"]:
                bodies.append(chunk_text_of(ref, docs_dir))
        except DocsUnavailable:
            return "skipped", []
        except SourceMismatch as exc:
            problems.append(f"{cid}: {exc}")
            continue
        refs = case["source"]["chunks"]
        for claim in case["claims"]:
            span = claim.get("evidence_span")
            if not span:
                continue
            if not any(r["document"] == span["document"] and r["char_start"] <= span["start"] < span["end"] <= r["char_end"]
                       for r in refs):
                problems.append(f"{cid}: evidence_span {span['start']}-{span['end']} is outside the case's chunks")
                continue
            text = load_document(span["document"], docs_dir)[0][span["start"]:span["end"]]
            if sha256_text(text) != span["span_sha256"]:
                problems.append(f"{cid}: evidence_span hash differs from the document text")
        haystack = "\n".join(bodies)
        facts = case.get("evidence_facts", {})
        for term in facts.get("absent", []):
            if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", haystack, re.I):
                problems.append(f"{cid}: term {term!r} is asserted absent from the evidence but occurs in it")
        for term in facts.get("present", []):
            if not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", haystack, re.I):
                problems.append(f"{cid}: term {term!r} is asserted present in the evidence but does not occur")
    return ("failed" if problems else "verified"), problems


# ------------------------------------------------------------------ materialising for the runner

def materialize(case: Dict[str, Any], docs_dir: str = DOCS_DIR) -> Dict[str, Any]:
    """A schema-v1 shaped case (flat retrieved chunks rebuilt from the documents) for run_contract."""
    retrieved = []
    for ref in case["source"]["chunks"]:
        retrieved.append({"filename": ref.get("filename_override") or ref["document"], "page": ref.get("page"),
                          "text": chunk_text_of(ref, docs_dir)})
    out = {"id": case["id"], "category": case["category"], "rule_ids": case.get("rule_ids", []),
           "question": case["question"], "operation": case["operation"], "retrieved": retrieved,
           "shown": case["shown"], "answer": case["answer"], "labels": case["labels"]}
    if "contract" in case:
        out["contract"] = case["contract"]
    return out


# ------------------------------------------------------------------ blind second pass

BLIND_RUBRIC = """\
You are labelling answers against supplied evidence ONLY. Do not use outside knowledge: a statement that is
true in the world but not stated in the evidence is NOT supported.

For each item you get a question, numbered sources (the numbered ones are what the answerer saw; retrieved-only
sources are marked), and an answer. Produce, for each item:

claims: split the answer into atomic claims. For each give a verdict:
  supported     the shown sources state it
  contradicted  the shown sources state something incompatible with it
  unsupported   the shown sources neither state nor contradict it
content_support (from the claims): supported = all claims supported; contradicted = any claim contradicted;
  partially_supported = at least one supported and at least one unsupported (none contradicted); unsupported =
  none supported and none contradicted; not_applicable = the answer declines to answer or is empty.
citation_validity: judge the [Source N] markers.
  This is REFERENTIAL validity: does the marker point at the right place? It is independent of whether the claim
  is true or supported (that belongs to content_support).
  valid: every marker is well-formed, its number is within the shown sources, and it does not point away from the
    source that states the claim. A claim that NO shown source states (unsupported) or that a source contradicts
    does not make its citation misattributed: the marker still refers to a source that was provided.
  missing: no [Source N] marker at all, or another format such as "(Source 1)".
  missing_for_some_claims: some claims have a marker and others have none.
  misattributed: the marker points at a source that does NOT state the claim although ANOTHER shown source does
    (wrong source), or the marker/answer gives a wrong provenance (a source identity the answerer was not given).
  out_of_range: a marker number is 0 or larger than the number of shown sources.
  not_applicable: the answer is empty or declines to answer (it makes no claim to cite).
premise_validity: valid, or invalid when the QUESTION assumes something that NONE of the retrieved sources
  (shown and retrieved-only) support.
abstention: not_applicable (the answer makes claims), appropriate (the answer declines and the sources really lack
  the answer), inappropriate (the answer declines although the sources contain it).
should_flag: true if content_support is partially_supported, unsupported or contradicted, OR citation_validity is
  not valid (missing, missing_for_some_claims, misattributed, out_of_range), OR premise_validity is invalid;
  otherwise false; null if abstention is not not_applicable or the answer is empty.
ambiguous: true if a careful reader could reasonably label any field differently; add a one-line note.

Reply with ONLY a JSON list, one object per item, in the given order, with keys:
id, claims (list of {text, verdict}), content_support, citation_validity, premise_validity, abstention,
should_flag, ambiguous, note."""


def blind_packets(cases: Sequence[Dict[str, Any]], seed: int = 20260101, docs_dir: str = DOCS_DIR) -> List[Dict[str, Any]]:
    """Packets for the blind labeller: question, evidence, answer only. Opaque ids, shuffled order.
    Returns [{'blind_id', 'case_id', 'text'}]; the case_id mapping must not be shown to the labeller."""
    order = list(range(len(cases)))
    random.Random(seed).shuffle(order)
    packets = []
    for n, index in enumerate(order, 1):
        case = cases[index]
        lines = [f"ITEM B{n:02d}", f"Question: {case['question']}", ""]
        for i, ref in enumerate(case["source"]["chunks"], 1):
            tag = f"Source {i}" if i <= case["shown"] else f"Retrieved-only source {i} (not shown to the answerer)"
            lines += [f"--- {tag} ---", chunk_text_of(ref, docs_dir), ""]
        if not case["source"]["chunks"]:
            lines += ["(no sources were retrieved)", ""]
        lines += [f"Answer: {case['answer']}", ""]
        packets.append({"blind_id": f"B{n:02d}", "case_id": case["id"], "text": "\n".join(lines)})
    return packets


# ------------------------------------------------------------------ report and CLI

def validate_all(docs_dir: str = DOCS_DIR) -> Dict[str, Any]:
    by_split = {s: load_split(s) for s in SPLIT_FILES if os.path.isfile(SPLIT_FILES[s])}
    problems: List[str] = []
    for split, cases in by_split.items():
        problems += validate_structure(cases, split)
    ids = [c["id"] for cases in by_split.values() for c in cases]
    if len(ids) != len(set(ids)):
        problems.append("ids are not unique across the split files")
    problems += validate_groups(by_split)
    status, source_problems = verify_sources([c for cases in by_split.values() for c in cases], docs_dir)
    return {"structure_and_split_problems": problems, "source_verification": status,
            "source_problems": source_problems, "summary": split_summary(by_split)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    show = sub.add_parser("show")
    show.add_argument("case_id")
    packet = sub.add_parser("packet")
    packet.add_argument("--out")
    run = sub.add_parser("run")
    run.add_argument("--split", choices=["dev", "test"], required=True)
    run.add_argument("--allow-test", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.command == "validate":
        report = validate_all()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if report["source_verification"] == "skipped":
            print("SOURCE VERIFICATION SKIPPED: benchmark documents are not available locally", file=sys.stderr)
        return 1 if report["structure_and_split_problems"] or report["source_problems"] else 0
    cases = [c for s in SPLIT_FILES if os.path.isfile(SPLIT_FILES[s]) for c in load_split(s)]
    if args.command == "show":
        case = next((c for c in cases if c["id"] == args.case_id), None)
        if case is None:
            print("no such case", file=sys.stderr)
            return 2
        print(json.dumps(case, indent=2, ensure_ascii=False))
        for i, ref in enumerate(case["source"]["chunks"], 1):
            print(f"\n--- Source {i} ({ref['document']} chunk {ref['chunk_index']}) ---\n{chunk_text_of(ref)}")
        return 0
    if args.command == "packet":
        text = "\n\n".join(p["text"] for p in blind_packets(cases))
        if args.out:
            open(args.out, "w", encoding="utf-8", newline="\n").write(BLIND_RUBRIC + "\n\n" + text + "\n")
        else:
            print(BLIND_RUBRIC + "\n\n" + text)
        return 0
    if args.split == "test":
        if not args.allow_test:
            print("The test split is read only with --allow-test.", file=sys.stderr)
            return 2
        print("NOTICE: running the held-out test split.", file=sys.stderr)
    spec = importlib.util.spec_from_file_location("grounding_run_contract", os.path.join(HERE, "run_contract.py"))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    split_cases = load_split(args.split)
    try:
        report = runner.evaluate_cases([materialize(c) for c in split_cases])
    except (runner.RunnerError, DocsUnavailable, SourceMismatch) as exc:
        print(f"RUNNER ERROR: {exc}", file=sys.stderr)
        return 2
    print(runner.render_text(report, f"M3 {args.split} split"))
    return 1 if report["mismatched"] else 0


if __name__ == "__main__":
    sys.exit(main())
