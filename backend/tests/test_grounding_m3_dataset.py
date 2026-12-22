"""M3 dataset mechanics: schema, truth derivation, groups/splits, source references, optional contracts.

Tests that need the benchmark documents (rebuilding chunks) are SKIPPED, not passed, when the
documents are not available locally (they are not stored in the repository), like test_benchmark_data.
Nothing here judges the checker against the truth labels (that is M4); labels are never edited.
"""
import copy
import importlib.util
import json
import os

import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUNDING = os.path.join(BACKEND_DIR, "evaluation", "grounding")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(GROUNDING, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m3 = _load("grounding_m3_dataset", "m3_dataset.py")
runner = _load("grounding_run_contract_m3", "run_contract.py")

DOCS = all(os.path.isfile(os.path.join(m3.DOCS_DIR, f)) for f in
           ("rfc8259.txt", "rfc7519.txt", "rfc6902.txt", "pep-0008.txt"))
needs_docs = pytest.mark.skipif(not DOCS, reason="benchmark documents are not available locally (source checks skipped)")


@pytest.fixture(scope="module")
def splits():
    return {s: m3.load_split(s) for s in ("dev", "test")}


@pytest.fixture
def pair(splits):
    return copy.deepcopy(splits["dev"]), copy.deepcopy(splits["test"])


# ------------------------------------------------------------------ the pilot files

def _pilot(cases):
    return [c for c in cases if c["id"].startswith("m3p-")]


def test_pilot_is_well_formed_and_split_files_match(splits):
    assert len(_pilot(splits["dev"])) + len(_pilot(splits["test"])) == 15      # the accepted pilot is preserved
    for split, cases in splits.items():
        assert m3.validate_structure(cases, split) == []
    ids = [c["id"] for cases in splits.values() for c in cases]
    assert len(ids) == len(set(ids))


def test_no_family_crosses_the_split_and_templates_are_held_out(splits):
    assert m3.validate_groups(splits) == []
    summary = m3.split_summary(splits)
    assert summary["templates_only_in_test"] and summary["templates_only_in_dev"]
    assert set(summary["templates_only_in_test"]).isdisjoint(summary["templates_only_in_dev"])


def test_pilot_has_no_stored_benchmark_text(splits):
    # evidence is referenced by hash and offsets only: no chunk text field anywhere
    for cases in splits.values():
        for case in cases:
            for ref in case["source"]["chunks"]:
                assert "text" not in ref and len(ref["text_sha256"]) == 64
            for claim in case["claims"]:
                assert "text" not in (claim["evidence_span"] or {})


def test_every_case_derives_its_truth_from_its_claims(splits):
    for cases in splits.values():
        for case in cases:
            labels = case["labels"]
            assert labels["content_support"] == m3.derive_content_support(case["claims"], labels["abstention"], case["answer"])
            assert labels["should_flag"] == m3.expected_should_flag(case)


def test_second_pass_file_matches_case_annotations_and_adjudications(splits):
    data = json.load(open(os.path.join(GROUNDING, "second_pass_m3_pilot.json"), encoding="utf-8"))
    by_case = {r["case_id"]: r for r in data["comparison"]}
    adjudicated = {a["case_id"] for a in data["adjudication"]}
    for cases in splits.values():
        for case in _pilot(cases):
            row = by_case[case["id"]]
            record = case["annotation"]["second_pass"]
            assert record["agreed"] == row["agree_on_all_fields"]                  # the original comparison is preserved
            assert record["differing_fields"] == row["differing_fields"]
            if case["id"] in adjudicated:
                assert case["label_status"] in ("adjudicated", "ambiguous")
                assert case["annotation"]["adjudication"]["rubric_version"] == "v2"
            else:
                assert case["label_status"] == "agreed" and row["agree_on_all_fields"]
    assert len(data["raw_output"]) == 15 and len(data["comparison"]) == 15
    assert data["rubric_version"] == "v1" and data["rubric_v2_sha256"] != data["rubric_sha256"]


def test_adjudication_outcomes_for_the_pilot(splits):
    cases = {c["id"]: c for cs in splits.values() for c in cs}
    assert cases["m3p-010"]["labels"]["citation_validity"] == "not_applicable"
    assert cases["m3p-010"]["annotation"]["adjudication"]["label_changed"] is True
    for cid in ("m3p-008", "m3p-015"):                       # unsupported claim, well-formed in-range marker
        assert cases[cid]["labels"]["citation_validity"] == "valid"
        assert cases[cid]["annotation"]["adjudication"]["label_changed"] is False
        assert cases[cid]["label_status"] == "adjudicated"
    assert cases["m3p-007"]["label_status"] == "ambiguous" and cases["m3p-007"]["ambiguity_note"]
    assert cases["m3p-007"]["labels"]["content_support"] == "contradicted"        # not silently changed


def test_declining_answers_have_no_citation_validity(splits):
    seed = [json.loads(l) for l in open(os.path.join(GROUNDING, "cases_seed.jsonl"), encoding="utf-8")]
    for case in seed + [c for cs in splits.values() for c in cs]:
        if case["labels"]["abstention"] != "not_applicable":
            assert case["labels"]["citation_validity"] == "not_applicable", case["id"]


def test_validator_rejects_a_declining_answer_with_a_citation_label_and_unrecorded_adjudication(pair):
    dev, test = pair
    case = next(c for c in test if c["labels"]["abstention"] != "not_applicable")
    case["labels"]["citation_validity"] = "valid"
    assert "declining answer makes no claim" in " ".join(m3.validate_structure([case], "test"))
    other = copy.deepcopy(dev[0])
    other["label_status"] = "adjudicated"
    other["annotation"].pop("adjudication", None)
    assert "needs annotation.adjudication" in " ".join(m3.validate_structure([other], "dev"))


def test_blind_rubric_states_the_referential_rule():
    assert m3.RUBRIC_VERSION == "v2"
    text = m3.BLIND_RUBRIC
    assert "REFERENTIAL" in text and "does not make its citation misattributed" in text
    assert "not_applicable: the answer is empty or declines to answer" in text


# ------------------------------------------------------------------ derivation rules

@pytest.mark.parametrize("verdicts,expected", [
    (["supported"], "supported"), (["supported", "supported"], "supported"),
    (["supported", "unsupported"], "partially_supported"), (["unsupported"], "unsupported"),
    (["unsupported", "unsupported"], "unsupported"), (["contradicted"], "contradicted"),
    (["supported", "contradicted"], "contradicted"), (["unsupported", "contradicted"], "contradicted"),
])
def test_content_support_derivation(verdicts, expected):
    claims = [{"text": "x", "verdict": v} for v in verdicts]
    assert m3.derive_content_support(claims, "not_applicable", "an answer") == expected


def test_declined_or_empty_answers_are_not_applicable():
    assert m3.derive_content_support([], "appropriate", "no") == "not_applicable"
    assert m3.derive_content_support([{"text": "x", "verdict": "supported"}], "not_applicable", "  ") == "not_applicable"


# ------------------------------------------------------------------ structure checks catch errors

def test_structure_rejects_bad_labels_and_missing_fields(pair):
    dev, _ = pair
    dev[0]["labels"]["content_support"] = "unsupported"          # no longer follows from the claims
    dev[1]["labels"]["should_flag"] = not dev[1]["labels"]["should_flag"]
    del dev[2]["group_id"]
    dev[3]["category"] = "nope"
    dev[4]["split"] = "test"
    problems = " | ".join(m3.validate_structure(dev, "dev"))
    for fragment in ("content_support does not follow", "should_flag does not match", "missing keys",
                     "invalid category", "stored in the dev file"):
        assert fragment in problems


def test_claim_span_rules_and_ambiguity_note(pair):
    dev, _ = pair
    supported = next(c for c in dev if c["claims"] and c["claims"][0]["verdict"] == "supported")
    supported["claims"][0]["evidence_span"] = None
    unsupported = next(c for c in dev if c["claims"] and c["claims"][0]["verdict"] == "unsupported")
    unsupported["claims"][0]["evidence_span"] = {"document": "x", "start": 0, "end": 1, "span_sha256": "0"}
    dev[0]["label_status"] = "ambiguous"
    problems = " | ".join(m3.validate_structure(dev, "dev"))
    assert "needs an evidence_span" in problems and "has no evidence_span" in problems and "needs an ambiguity_note" in problems


def test_malformed_contract_is_rejected_but_a_missing_one_is_fine(pair):
    dev, _ = pair
    case = next(c for c in dev if "contract" not in c)
    assert m3.validate_structure([case], "dev") == []
    case["contract"] = {"status": "great", "stage": "post", "codes_include": [], "codes_exclude": []}
    assert "malformed contract" in " ".join(m3.validate_structure([case], "dev"))


# ------------------------------------------------------------------ leakage checks

def test_a_group_spanning_the_split_is_detected(pair):
    dev, test = pair
    test[0]["group_id"] = dev[0]["group_id"]
    problems = " | ".join(m3.validate_groups({"dev": dev, "test": test}))
    assert "family crosses the split" in problems


def test_overlapping_chunks_across_the_split_are_detected_even_with_different_group_ids(pair):
    dev, test = pair
    a = dev[0]["source"]["chunks"][0]
    b = test[0]["source"]["chunks"][0]
    b.update(document=a["document"], chunk_index=a["chunk_index"] + 1, char_start=a["char_end"] - 150,
             char_end=a["char_end"] + 850)
    problems = " | ".join(m3.validate_groups({"dev": dev, "test": test}))
    assert "family crosses the split" in problems


def test_same_benchmark_question_across_the_split_is_detected(pair):
    dev, test = pair
    dev_case = next(c for c in dev if c["source"]["benchmark_question_id"])
    test[0]["source"]["benchmark_question_id"] = dev_case["source"]["benchmark_question_id"]
    assert "family crosses the split" in " ".join(m3.validate_groups({"dev": dev, "test": test}))


def test_mutation_parent_group_ties_a_mutation_to_its_parent(pair):
    dev, test = pair
    test[0]["mutation"] = {"parent_id": dev[0]["id"], "parent_group": dev[0]["group_id"], "operator": "x"}
    assert "family crosses the split" in " ".join(m3.validate_groups({"dev": dev, "test": test}))


def test_exact_and_cross_split_near_duplicates_are_detected(pair):
    dev, test = pair
    clone = copy.deepcopy(dev[0])
    clone["id"] = "dup-1"
    clone["group_id"] = "g-other"
    clone["source"]["chunks"] = [dict(clone["source"]["chunks"][0], document="rfc7519.txt", chunk_index=60,
                                      char_start=900000, char_end=901000)]
    clone["source"]["benchmark_question_id"] = None
    problems = " | ".join(m3.validate_groups({"dev": dev + [clone], "test": test}))
    assert "duplicate question+answer" in problems
    near = copy.deepcopy(clone)
    near["id"] = "dup-2"
    near["split"] = "test"
    near["answer"] = near["answer"] + " Indeed."
    assert "near-duplicate across the split" in " ".join(m3.validate_groups({"dev": dev, "test": test + [near]}))


def test_template_and_group_caps(pair):
    dev, test = pair
    extra = []
    for i in range(m3.MAX_PER_TEMPLATE + 1):
        c = copy.deepcopy(dev[0])
        c.update(id=f"x-{i}", template_id="T-cap", question=f"q {i}", answer=f"a {i}")
        c["source"]["benchmark_question_id"] = None
        extra.append(c)
    problems = " | ".join(m3.validate_groups({"dev": dev + extra, "test": test}))
    assert "template T-cap" in problems


# ------------------------------------------------------------------ source references

@needs_docs
def test_all_pilot_sources_rebuild_and_match_their_references(splits):
    cases = [c for cs in splits.values() for c in cs]
    status, problems = m3.verify_sources(cases)
    assert (status, problems) == ("verified", [])


@needs_docs
def test_tampered_references_are_caught(pair):
    dev, _ = pair
    case = next(c for c in dev if c["claims"] and c["claims"][0]["evidence_span"])
    bad_chunk = copy.deepcopy(case)
    bad_chunk["source"]["chunks"][0]["text_sha256"] = "0" * 64
    assert m3.verify_sources([bad_chunk])[0] == "failed"
    bad_span = copy.deepcopy(case)
    bad_span["claims"][0]["evidence_span"]["span_sha256"] = "0" * 64
    assert any("span hash" in p for p in m3.verify_sources([bad_span])[1])
    bad_fact = copy.deepcopy(case)
    bad_fact["evidence_facts"] = {"absent": ["the"]}
    assert any("asserted absent" in p for p in m3.verify_sources([bad_fact])[1])
    bad_doc = copy.deepcopy(case)
    bad_doc["source"]["chunks"][0]["doc_sha256"] = "0" * 64
    assert m3.verify_sources([bad_doc])[0] == "failed"


def test_missing_documents_are_reported_as_skipped_not_verified(splits, tmp_path):
    status, problems = m3.verify_sources(splits["dev"], docs_dir=str(tmp_path))
    assert status == "skipped" and problems == []


@needs_docs
def test_materialized_cases_have_the_adapter_ready_flat_shape(splits):
    case = next(c for c in splits["dev"] if c["id"] == "m3p-015")
    flat = m3.materialize(case)
    assert flat["retrieved"][0]["filename"] == "jsonpatch-notes.txt"        # the override, not the document name
    assert "application/json" in flat["retrieved"][0]["text"] and flat["shown"] == 1
    multi = m3.materialize(next(c for c in splits["dev"] if c["id"] == "m3p-013"))
    assert len(multi["retrieved"]) == 2 and multi["shown"] == 2


# ------------------------------------------------------------------ runner: optional contract

@needs_docs
def test_runner_handles_cases_with_and_without_a_contract(splits):
    report = runner.evaluate_cases([m3.materialize(c) for c in splits["dev"]])
    with_contract = [c["id"] for c in splits["dev"] if "contract" in c]
    assert report["no_contract"] == len(splits["dev"]) - len(with_contract)
    assert not set(report["no_contract_ids"]) & set(with_contract)
    assert report["nondeterministic_ids"] == []
    assert report["passed"] + report["mismatched"] == len(with_contract)
    text = runner.render_text(report, "test")
    assert "SKIP  " in text and "Without contract" in text


def test_contractless_synthetic_case_is_skipped_not_failed():
    case = {"id": "t-1", "category": "abstention", "rule_ids": [], "question": "Who walked on the Moon?",
            "retrieved": [{"filename": "a.txt", "page": None, "text": "Armstrong walked on the Moon."}],
            "shown": 1, "answer": "",
            "labels": {"content_support": "not_applicable", "citation_validity": "not_applicable",
                       "premise_validity": "valid", "abstention": "not_applicable", "should_flag": None, "detectable": "yes"}}
    assert runner.validate_cases([case]) == []
    report = runner.evaluate_cases([case])
    assert report["no_contract"] == 1 and report["mismatched"] == 0 and report["results"][0]["passed"] is None


# ------------------------------------------------------------------ blind packets and gating

@needs_docs
def test_blind_packets_contain_no_labels_categories_or_claims(splits):
    cases = [c for cs in splits.values() for c in cs]
    packets = m3.blind_packets(cases)
    assert sorted(p["case_id"] for p in packets) == sorted(c["id"] for c in cases)
    for packet in packets:
        text = packet["text"]
        assert packet["case_id"] not in text and "m3p-" not in text
        for case in cases:
            if case["id"] == packet["case_id"]:
                for secret in (case["category"], case["template_id"], case["group_id"], case["truth_rationale"],
                               case["labels"]["content_support"]):
                    assert secret not in text, secret
    assert [p["blind_id"] for p in packets] == [f"B{i:02d}" for i in range(1, len(cases) + 1)]
    assert packets == m3.blind_packets(cases)       # deterministic shuffle


def test_test_split_needs_an_explicit_flag(capsys):
    assert m3.main(["run", "--split", "test"]) == 2
    assert "--allow-test" in capsys.readouterr().err


# ------------------------------------------------------------------ the expanded dataset

PILOT_LINE_HASHES = {
    "dev": "43af0bef86d02d9cfb3137b2f51eac06caf2b555377ee1bdf3f3f1f1a9bf7802",
    "test": "4d3cc816b31209a798c626b98115a867658b70eb70ac6ee336e6094155360fdd",
}


@pytest.mark.parametrize("split", ["dev", "test"])
def test_pilot_lines_are_preserved_byte_for_byte(split):
    import hashlib
    with open(m3.SPLIT_FILES[split], "rb") as handle:
        lines = [l for l in handle.read().split(b"\n") if l.startswith(b'{"id": "m3p-')]
    assert hashlib.sha256(b"\n".join(lines) + b"\n").hexdigest() == PILOT_LINE_HASHES[split]


def test_expansion_is_well_formed_and_leak_free(splits):
    assert len(splits["dev"]) > 15 and len(splits["test"]) > 15
    assert m3.validate_groups(splits) == []
    for split, cases in splits.items():
        assert m3.validate_structure(cases, split) == []
        assert all(c["split"] == split for c in cases)
    groups = {s: {c["group_id"] for c in cases} for s, cases in splits.items()}
    assert groups["dev"].isdisjoint(groups["test"])
    ids = [c["id"] for cases in splits.values() for c in cases]
    assert len(ids) == len(set(ids))


def test_expansion_adjudication_outcomes(splits):
    cases = {c["id"]: c for cs in splits.values() for c in cs}
    t204, j166 = cases["m3-T20-4"], cases["m3-J16T17-6"]
    assert t204["labels"]["content_support"] == "contradicted" and t204["labels"]["should_flag"] is True
    assert j166["labels"]["content_support"] == "unsupported" and j166["claims"][0]["evidence_span"] is None
    assert j166["labels"]["should_flag"] is True and j166["split"] == "test"
    for cid in ("m3-T14E2-7", "m3-P11E13-7"):
        assert cases[cid]["label_status"] == "ambiguous" and cases[cid]["ambiguity_note"]
    for cid in ("m3-P20-2", "m3-T20-6", "m3-E33-2", "m3-E38-4"):
        assert cases[cid]["label_status"] == "adjudicated"
        assert cases[cid]["annotation"]["adjudication"]["label_changed"] is False
    assert not [c["id"] for c in cases.values() if c["label_status"] == "disputed"]
    data = json.load(open(os.path.join(GROUNDING, "second_pass_m3_expansion.json"), encoding="utf-8"))
    assert len(data["raw_output"]) == 164                       # the blind-review record itself is untouched
