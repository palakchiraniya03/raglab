"""Unit tests for app.services.grounding (pure, deterministic, no I/O, no models).

"supported" in these tests means term presence in the evidence only, never entailment.
Tests named *known_limitation* pin down behaviour the layer deliberately cannot detect or
that produces a false refusal; they exist so the limitation stays visible.
"""
import ast
import inspect
from pathlib import Path

import pytest

from app.services import grounding as g
from app.services.grounding import (
    build_evidence_index,
    check_answer,
    check_premise,
    combine,
    extract_anchors,
    fold_text,
    is_abstention,
    light_stem,
    normalize_number,
    parse_citations,
)

SMOKE = ("RAGLab Smoke Test\n\nThe Apollo program was a NASA human spaceflight initiative. "
         "Apollo 11 was the first mission to land humans on the Moon. Neil Armstrong and Buzz Aldrin "
         "walked on the lunar surface. The landing took place in July 1969.")
E2E = ("\ufeffRAGLab End-to-End Validation Document\n\nProject: Apollo Space Research\n\n"
       "The Apollo program was a NASA human spaceflight initiative. Apollo 11 was the first mission to "
       "land humans on the Moon. The landing took place in July 1969.")
VIRUS = "A virus is a small infectious agent that replicates only inside the living cells of an organism."


def codes(result, code=None):
    return [f for f in result.findings if code is None or f.code == code]


def terms(result, code):
    return sorted(f.term for f in result.findings if f.code == code)


# ------------------------------------------------------------------ purity


def test_module_imports_only_the_standard_library():
    tree = ast.parse(inspect.getsource(g))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "re", "unicodedata", "dataclasses", "typing"}, imported


def test_module_has_no_io_or_app_coupling():
    source = inspect.getsource(g)
    for forbidden in ("open(", "httpx", "requests", "socket", "sqlite", "qdrant", "ollama",
                      "app.services.retrieval", "app.api", "app.services.evaluation", "settings"):
        assert forbidden not in source, forbidden


def test_public_functions_take_no_scores():
    for fn in (check_premise, check_answer, build_evidence_index, extract_anchors, parse_citations):
        for name in inspect.signature(fn).parameters:
            assert "score" not in name, (fn.__name__, name)


def test_only_the_grounding_adapter_imports_the_grounding_module():
    app_dir = Path(g.__file__).resolve().parent.parent
    importers = set()
    for path in app_dir.rglob("*.py"):
        if path.name == "grounding.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            if any(n == "app.services.grounding" or n.startswith("app.services.grounding.") for n in names):
                importers.add(path.name)
    assert importers == {"grounding_adapter.py"}, importers


# ------------------------------------------------------------ normalisation


def test_fold_text_removes_bom_accents_and_case():
    assert fold_text("\ufeffCaf\u00e9 \u201cMars\u201d \u2013 NASA") == 'cafe "mars" - nasa'


@pytest.mark.parametrize("raw,expected", [
    ("1,969", "1969"), ("1969", "1969"), ("six", "6"), ("6", "6"), ("20th", "20"), ("20", "20"),
    ("twenty-one", "21"), ("twenty one", "21"), ("thirty", "30"), ("eleven", "11"),
    ("3.10", "3.1"), ("3.1", "3.1"), ("007", "7"), ("0.50", "0.5"), ("-5", "-5"),
])
def test_number_equivalences(raw, expected):
    assert normalize_number(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("3.10", "3.1"), ("3.00", "3"), ("3.0", "3"), ("0.50", "0.5"), ("0.00", "0"), ("10.10", "10.1"),
    ("30.0", "30"), ("100.0", "100"), ("0.05", "0.05"), ("3.01", "3.01"), ("3.", "3"),
    ("-3.10", "-3.1"), ("-3.00", "-3"), ("-0.50", "-0.5"), ("-0.0", "0"), ("1,000.50", "1000.5"),
])
def test_decimal_trailing_zeros_are_dropped_only_from_the_fraction(raw, expected):
    assert normalize_number(raw) == expected


def test_decimals_and_integers_stay_distinct():
    for a, b in [("3.1", "31"), ("3.1", "3"), ("3.01", "3.1"), ("0.5", "5"), ("0.05", "0.5"),
                 ("-3.1", "3.1"), ("30", "3"), ("100", "10")]:
        assert normalize_number(a) != normalize_number(b), (a, b)


def test_decimal_normalisation_in_questions_answers_and_evidence():
    assert extract_anchors("The ratio is 3.10, then 3.00, then 0.50, offset -3.10.").numbers == \
        frozenset({"3.1", "3", "0.5", "-3.1"})
    ev = build_evidence_index(["The value was 3.1 and the rate 0.5 and the size 3."])
    assert check_premise("Is it 3.10?", ev).status == "supported"
    assert check_premise("Is it 3.00?", ev).status == "supported"
    assert check_premise("Is it 0.50?", ev).status == "supported"
    assert check_premise("Is it -3.10?", ev).status == "rejected"      # sign matters
    assert check_premise("Is it 31?", ev).status == "rejected"         # not merged with 3.1


@pytest.mark.parametrize("a,b", [
    ("1969", "1970"), ("1969", "19690"), ("1.969", "1969"), ("5", "-5"), ("11", "111"),
    ("six", "16"), ("twenty", "2"), ("3.1", "31"), ("1,969", "1,970"),
])
def test_distinct_numbers_are_not_merged(a, b):
    assert normalize_number(a) != normalize_number(b)


@pytest.mark.parametrize("raw", ["1960s", "one hundred", "two thousand", "HS256", "no digits here",
                                 "3 and 4"])
def test_normalize_number_declines_to_guess(raw):
    assert normalize_number(raw) is None


def test_light_stem_is_conservative():
    assert light_stem("moons") == "moon"
    assert light_stem("cities") == "city"
    assert light_stem("classes") == "class"
    assert light_stem("mars") == "mars"          # short words keep their s
    assert light_stem("status") == "status"
    assert light_stem("analysis") == "analysis"
    assert light_stem("Armstrong's") == "armstrong"


# ------------------------------------------------------------------ anchors


def test_anchors_for_the_mars_question():
    a = extract_anchors("Who was the first astronaut to walk on Mars? Provide the source supporting your answer.")
    assert a.names == frozenset({"mars"})
    assert not a.numbers and not a.dates and not a.acronyms
    assert not a.initial   # "Who" and "Provide" are stop/instruction words


def test_anchors_for_the_apollo_question():
    a = extract_anchors("When did Apollo 11 land on the Moon?")
    assert a.names == frozenset({"apollo", "moon"})
    assert a.numbers == frozenset({"11"})


def test_sentence_initial_capitalised_words_are_weak_not_strong():
    a = extract_anchors("Armstrong walked on which body?")
    assert "armstrong" in a.initial
    assert "armstrong" not in a.names
    assert a.strong() == []


def test_word_also_seen_in_lower_case_is_weak():
    a = extract_anchors("Explain how Graph traversal works on a graph")
    assert "graph" in a.initial and "graph" not in a.names


def test_lowercase_text_yields_no_names():
    a = extract_anchors("who walked on mars and when")
    assert a.strong() == []


def test_acronyms_and_alphanumeric_tokens_are_strong_even_when_initial():
    a = extract_anchors("HS256 is a signing algorithm. NASA ran Apollo 11")
    assert {"hs256", "nasa"} <= a.acronyms


def test_all_caps_heading_sentence_yields_no_names():
    assert extract_anchors("WHO WAS THE FIRST ASTRONAUT").strong() == []


def test_possessive_and_hyphenated_forms():
    a = extract_anchors("Which mission carried Armstrong's crew and the Breadth-First team?")
    assert "armstrong" in a.names
    assert "breadth" in a.names or "breadth" in a.initial


def test_citation_markers_and_plain_source_references_are_not_terms():
    a = extract_anchors("The landing was in July 1969 [Source 1]. See Source 2 and [Sources 1 and 3].")
    assert a.numbers == frozenset({"1969"})
    assert "source" not in a.names | a.initial


def test_list_numbering_is_not_a_number():
    assert extract_anchors("1. The Moon landing\n2. The splashdown").numbers == frozenset()


def test_month_names_are_dates_only_in_date_contexts():
    assert extract_anchors("Apollo 11 landed in July 1969").dates == frozenset({"july"})
    assert extract_anchors("It landed on 20 Jul 1969").dates == frozenset({"july"})
    assert extract_anchors("He may march on Monday").dates == frozenset()      # ordinary words
    assert extract_anchors("May I ask about Apollo?").dates == frozenset()     # sentence-initial modal


def test_iso_date_is_decomposed():
    a = extract_anchors("The landing was on 1969-07-20.")
    assert a.numbers == frozenset({"1969", "20"}) and a.dates == frozenset({"july"})


def test_the_bare_word_one_is_not_a_number_anchor():
    assert extract_anchors("One of the crew walked on the Moon").numbers == frozenset()
    assert extract_anchors("Three crew members").numbers == frozenset({"3"})


# --------------------------------------------------------- premise (pre-stage)


def test_apollo_answerable_question_is_supported():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_premise("When did Apollo 11 land on the Moon?", ev)
    assert r.status == "supported" and r.stage == "pre"
    assert not [f for f in r.findings if f.severity != "info"]


def test_mars_false_premise_is_rejected_when_all_strong_anchors_absent():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_premise("Who was the first astronaut to walk on Mars? Provide the source supporting your answer.", ev)
    assert r.status == "rejected"
    assert terms(r, "premise_term_absent") == ["mars"]
    assert all(f.severity == "failure" for f in codes(r, "premise_term_absent"))


def test_mixed_present_and_missing_anchors_only_warn():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_premise("What did Armstrong say about Mars?", ev)
    assert r.status == "warning"
    assert terms(r, "premise_term_absent") == ["mars"]
    assert codes(r, "premise_term_absent")[0].severity == "warning"


def test_rejection_requires_every_strong_anchor_to_be_absent():
    ev = build_evidence_index([SMOKE])
    # "1969" is present, "Mars" is absent: one present anchor prevents rejection.
    r = check_premise("Who first walked on Mars in 1969?", ev)
    assert r.status == "warning"


def test_unsupported_question_with_topically_related_chunks():
    ev = build_evidence_index([SMOKE, E2E, VIRUS])
    r = check_premise("Which engine powered the Saturn V rocket's third stage?", ev)
    assert r.status == "rejected"
    assert "saturn" in terms(r, "premise_term_absent")


def test_paraphrase_without_new_entities_is_supported():
    ev = build_evidence_index([SMOKE])
    r = check_premise("When did humans first set foot on the Moon?", ev)
    assert r.status == "supported"


def test_known_limitation_alias_is_a_false_refusal():
    # "Red Planet" is an alias for Mars, but no chunk uses it: the check cannot know.
    ev = build_evidence_index([SMOKE])
    r = check_premise("When did the Red Planet receive its first rover?", ev)
    assert r.status == "rejected"


def test_known_limitation_lowercase_question_is_not_checked():
    ev = build_evidence_index([SMOKE])
    assert check_premise("who walked on mars", ev).status == "not_checked"


def test_sentence_initial_entity_never_drives_rejection():
    ev = build_evidence_index([SMOKE])
    r = check_premise("Neptune has how many moons?", ev)
    assert r.status == "not_checked"


def test_known_limitation_false_premise_from_common_words_is_not_detected():
    ev = build_evidence_index([SMOKE])
    assert check_premise("Who walked on the sun?", ev).status == "not_checked"


def test_multi_hop_question_uses_the_union_of_chunks():
    ev = build_evidence_index([
        "Michael Collins piloted the command module of Apollo 11.",
        "The Apollo program was run by NASA and began in 1961.",
    ])
    r = check_premise("Which agency ran the program in which Michael Collins flew in 1961?", ev)
    assert r.status == "supported"


def test_name_found_only_in_a_dropped_chunk_is_not_missing_when_all_retrieved_chunks_are_indexed():
    chunks = [SMOKE, E2E, VIRUS, "Sally Ride flew on the Challenger orbiter in 1983."]
    q = "What did Sally Ride fly?"
    assert check_premise(q, build_evidence_index(chunks[:3])).status == "rejected"
    assert check_premise(q, build_evidence_index(chunks)).status == "supported"


def test_premise_with_no_evidence_is_not_checked():
    r = check_premise("Who walked on Mars?", build_evidence_index([]))
    assert r.status == "not_checked" and codes(r)[0].code == "no_evidence"


# ----------------------------------------------------- numbers and dates in use


@pytest.mark.parametrize("question,chunk,expected", [
    ("Was Apollo 11 in July 20, 1969?", "Apollo 11 landed on 20 July 1969.", "supported"),
    ("Was Apollo 11 in 20 July 1969?", "Apollo 11 landed on July 20, 1969.", "supported"),
    ("Was Apollo 11 on the 20th of July 1969?", "Apollo 11 landed on July 20, 1969.", "supported"),
    ("Was Apollo 11 on July 20, 1969?", "Apollo 11 landed on 1969-07-20.", "supported"),
    ("Was Apollo 11 on 1969-07-20?", "Apollo 11 landed on July 20, 1969.", "supported"),
    ("Was Apollo 11 on 21 July 1969?", "Apollo 11 landed on 20 July 1969.", "warning"),
    ("Did Apollo 11 land in 1970?", "Apollo 11 landed in 1969.", "warning"),
    ("Did Apollo 111 happen?", "Apollo 11 landed in 1969.", "warning"),
    ("Were there six crew?", "The crew had 6 members.", "supported"),
    ("Were there 6 crew?", "The crew had six members.", "supported"),
    ("Was it 1,969?", "It happened in 1969.", "supported"),
    ("Was the figure 1.969?", "The figure was 1969.", "rejected"),
    ("Is the offset -5?", "The offset is 5.", "rejected"),
])
def test_dates_and_numbers_in_questions(question, chunk, expected):
    assert check_premise(question, build_evidence_index([chunk])).status == expected


def test_answer_date_matches_prose_and_iso_evidence():
    ev = build_evidence_index(["Apollo 11 landed on the Moon on 1969-07-20."])
    assert check_answer("Apollo 11 landed on July 20, 1969. [Source 1]", ev).status == "supported"
    bad = check_answer("Apollo 11 landed on July 21, 1969. [Source 1]", ev)
    assert bad.status == "rejected" and terms(bad, "answer_term_absent") == ["21"]


# --------------------------------------------------------- substring traps


@pytest.mark.parametrize("question,chunk", [
    ("Is Mars habitable?", "Marsh grass grows along the coast."),
    ("Is Mars habitable?", "Marseille is a port city."),
    ("Who is Apollo?", "Apollonia was an ancient city."),
    ("Is Moon a name?", "Moonlight and Moonshine are different words."),
    ("Was it in 1969?", "The sequence 19690 appears in the table."),
])
def test_substring_traps_do_not_count_as_presence(question, chunk):
    assert check_premise(question, build_evidence_index([chunk])).status == "rejected"


def test_number_substring_trap_is_a_partial_miss():
    # "Apollo" is present, "11" is not (only "111" is): mixed anchors, so a warning.
    r = check_premise("Did Apollo 11 land?", build_evidence_index(["Apollo 111 is a fictional mission."]))
    assert r.status == "warning" and terms(r, "premise_term_absent") == ["11"]


def test_plural_and_possessive_forms_do_match():
    ev = build_evidence_index(["The astronauts' moons and Armstrong's boots."])
    assert check_premise("Which Moon had Armstrong?", ev).status == "supported"


def test_hyphenated_line_breaks_in_pdf_text_are_joined():
    ev = build_evidence_index(["The Apollo mission had a command mod-\nule and a lunar lander."])
    assert "module" in ev.tokens


# --------------------------------------------------------- citations


def test_parse_citations_formats():
    info = parse_citations("A [Source 1]. B [Source 2, 3]. C [Sources 1 and 3][source 2].", 3)
    assert [m.indices for m in info.markers] == [(1,), (2, 3), (1, 3), (2,)]
    assert info.cited == (1, 2, 3) and info.invalid == ()


def test_parse_citations_flags_invalid_indices():
    info = parse_citations("A [Source 0]. B [Source 7]. C [Source 1].", 3)
    assert info.cited == (1,) and info.invalid == (0, 7)


def test_parse_citations_ignores_non_markers():
    info = parse_citations("According to Source 1 and (Source 2) and [Source].", 3)
    assert info.markers == () and info.cited == () and info.invalid == ()
    assert parse_citations(None, 3).markers == ()


def test_long_unclosed_source_brackets_run_in_reasonable_time():
    import time
    hostile = "[Source " * 20000                 # 160,000 characters; was ~100 s before bounding
    start = time.perf_counter()
    info = parse_citations(hostile, 3)
    elapsed = time.perf_counter() - start
    assert info.markers == () and info.cited == () and info.invalid == ()
    assert elapsed < 2.0, elapsed
    start = time.perf_counter()
    check_answer("Apollo 11 landed on the Moon. " + hostile[:20000], build_evidence_index([SMOKE]))
    assert time.perf_counter() - start < 5.0


def test_bounded_marker_pattern_keeps_the_supported_formats():
    for text, expected in [("[Source 1]", [(1,)]), ("[ Source 1 ]", [(1,)]), ("[source 2]", [(2,)]),
                           ("[Source: 1]", [(1,)]), ("[Source 1, 2]", [(1, 2)]),
                           ("[Sources 1 and 3]", [(1, 3)]), ("[Source 1][Source 2]", [(1,), (2,)]),
                           ("[Source 1, Source 2]", [(1, 2)])]:
        assert [m.indices for m in parse_citations(text, 5).markers] == expected, text
    assert parse_citations("[Source " + "1, " * 40 + "]", 5).markers == ()   # body over the bound


def test_valid_citation_is_clean():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("Apollo 11 landed on the Moon in July 1969. [Source 1]", ev)
    assert r.status == "supported"
    assert not [f for f in r.findings if f.severity != "info"]
    assert r.citations.cited == (1,)


def test_invalid_citation_index_is_a_failure():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("Apollo 11 landed in July 1969. [Source 5]", ev)
    assert r.status == "rejected"
    assert terms(r, "citation_out_of_range") == ["5"]
    assert r.citations.invalid == (5,)


def test_explicit_n_sources_overrides_the_index_size():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("Apollo 11 landed in July 1969. [Source 2]", ev, n_sources=1)
    assert terms(r, "citation_out_of_range") == ["2"]


def test_missing_citation_is_only_a_warning():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Apollo 11 landed on the Moon in July 1969.", ev)
    assert r.status == "warning" and codes(r, "citation_missing")


def test_source_word_in_citation_is_not_treated_as_an_entity():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Apollo 11 landed on the Moon. [Source 1]", ev)
    assert r.status == "supported"


def test_misattributed_citation_is_a_warning_not_a_failure():
    ev = build_evidence_index([
        "Apollo 11 landed on the Moon in July 1969.",
        "Neil Armstrong and Buzz Aldrin walked on the lunar surface.",
    ])
    r = check_answer("The crew walked with Neil Armstrong on the lunar surface. [Source 1]", ev)
    assert r.status == "warning"
    assert terms(r, "citation_misattributed") == ["armstrong", "neil"]
    assert check_answer("The crew walked with Neil Armstrong on the lunar surface. [Source 2]", ev).status == "supported"


def test_citation_to_any_of_several_cited_chunks_counts():
    ev = build_evidence_index(["Apollo 11 landed in July 1969.", "Armstrong walked on the lunar surface."])
    r = check_answer("Apollo 11 and Armstrong are linked. [Source 1, 2]", ev)
    assert r.status == "supported"


# --------------------------------------------------- answers (post-stage)


def test_mars_answer_is_rejected_even_though_mars_is_in_the_question():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("The first astronaut to walk on Mars was Neil Armstrong. [Source 1]", ev)
    assert r.status == "rejected"
    assert terms(r, "answer_term_absent") == ["mars"]
    assert "mars" not in [f.term for f in r.findings if f.code == "answer_term_absent_weak"]


def test_faithful_off_topic_answer_is_term_supported():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("Neil Armstrong and Buzz Aldrin walked on the lunar surface. [Source 1]", ev)
    assert r.status == "supported"


def test_answer_numbers_absent_from_evidence_are_failures():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Apollo 11 landed on the Moon in 1972. [Source 1]", ev)
    assert r.status == "rejected" and terms(r, "answer_term_absent") == ["1972"]


def test_sentence_initial_unknown_word_only_warns():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Unfortunately Apollo 11 landed on the Moon. [Source 1]", ev)
    assert r.status == "supported"   # "Unfortunately" is a stop word, so it is not an anchor
    r2 = check_answer("Houston received the signal. [Source 1]", ev)
    assert r2.status == "warning" and terms(r2, "answer_term_absent_weak") == ["houston"]


def test_known_limitation_sentence_initial_entity_escapes_failure():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Mars was visited first by the crew of Apollo 11. [Source 1]", ev)
    assert r.status == "warning"            # weak finding only; never "rejected"
    assert terms(r, "answer_term_absent_weak") == ["mars"]


def test_known_limitation_wrong_relation_between_present_entities_is_supported():
    # Aldrin, the Moon and the date are all in the evidence, but the claim is not what it says.
    ev = build_evidence_index([SMOKE])
    r = check_answer("Buzz Aldrin was the first person to walk on the Moon in July 1969. [Source 1]", ev)
    assert r.status == "supported"
    assert "presence only" in codes(r, "answer_terms_present")[0].detail


def test_supported_note_says_presence_only():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Apollo 11 landed on the Moon. [Source 1]", ev)
    assert "not verify" in r.note or "do not verify" in r.note


# -------------------------------------------------------------- abstention


@pytest.mark.parametrize("answer", [
    "I'm sorry, but I could not find any relevant information in the provided documents.",
    "The answer is not available in the provided documents.",
    "The context does not contain enough information to answer this.",
    "I do not know.",
    "The documents have no information about that.",
    "The text does not mention Mars.",
])
def test_abstentions_are_detected_and_skip_term_checks(answer):
    assert is_abstention(answer)
    r = check_answer(answer, build_evidence_index([SMOKE]))
    assert r.status == "not_checked" and codes(r)[0].code == "abstention"


@pytest.mark.parametrize("answer", [
    "Apollo 11 landed on the Moon in July 1969. [Source 1]",
    "Neil Armstrong walked on the lunar surface.",
])
def test_normal_answers_are_not_abstentions(answer):
    assert not is_abstention(answer)


@pytest.mark.parametrize("answer", [
    "Sorry about that.",                                   # no refusal phrase of its own
    "That figure is not available elsewhere.",
    "He did not mention it.",
    "Sorry, but Neil Armstrong walked on Mars.",
])
def test_generic_words_alone_do_not_make_an_abstention(answer):
    assert not is_abstention(answer)


def test_hedge_before_a_claim_is_checked_not_bypassed():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("Sorry, but Neil Armstrong walked on Mars.", ev)
    assert r.status == "rejected"
    assert terms(r, "answer_term_absent") == ["mars"]
    assert not codes(r, "abstention")


def test_refusal_phrase_followed_by_a_claim_with_evidence_backed_names_is_checked():
    ev = build_evidence_index([SMOKE, E2E])
    answer = "The context does not mention Mars, but Neil Armstrong walked on Mars in 1999. [Source 1]"
    assert is_abstention(answer)             # the phrase is there ...
    r = check_answer(answer, ev)             # ... but Armstrong is evidence-backed, so it is checked
    assert r.status == "rejected" and not codes(r, "abstention")
    assert terms(r, "answer_term_absent") == ["1999", "mars"]


def test_pure_refusal_naming_only_absent_terms_is_an_abstention():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("The text does not mention Mars.", ev)
    assert r.status == "not_checked" and codes(r)[0].code == "abstention"


def test_could_not_find_refusal_is_an_abstention():
    ev = build_evidence_index([SMOKE, E2E])
    r = check_answer("I'm sorry, but I could not find any relevant information in the provided documents.", ev)
    assert r.status == "not_checked" and codes(r)[0].code == "abstention"


def test_sorry_alone_no_longer_makes_a_claim_an_abstention():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Sorry, but Mars is red.", ev)
    assert r.status == "rejected" and terms(r, "answer_term_absent") == ["mars"]


def test_known_limitation_claim_next_to_a_real_refusal_phrase_without_backed_names():
    # A genuine refusal phrase plus a claim about terms that are absent from the evidence, with
    # no evidence-backed named term in the answer, is still read as a pure abstention.
    ev = build_evidence_index([SMOKE])
    answer = "The documents do not mention it, but Mars is red."
    assert is_abstention(answer)
    r = check_answer(answer, ev)
    assert r.status == "not_checked" and codes(r)[0].code == "abstention"


def test_pure_abstention_is_never_reported_as_supported():
    ev = build_evidence_index([SMOKE])
    for answer in ("I could not find that in the documents.", "The text does not mention Mars."):
        r = check_answer(answer, ev)
        assert r.status == "not_checked"
        assert [f.code for f in r.findings] == ["abstention"]
        assert r.citations is None
    # combine(): an unchecked abstention does not mask a pre-stage verdict, and adds no support
    pre = check_premise("Who first reached Mars?", ev)                 # rejected
    assert combine(pre, check_answer("The text does not mention Mars.", ev)).status == "rejected"


def test_empty_answer_and_empty_evidence_are_not_checked():
    assert check_answer("", build_evidence_index([SMOKE])).status == "not_checked"
    assert check_answer(None, build_evidence_index([SMOKE])).status == "not_checked"
    assert check_answer("Apollo 11 landed.", build_evidence_index([])).status == "not_checked"


# ------------------------------------------------------------ combine


def test_combine_takes_the_more_severe_status():
    ev = build_evidence_index([SMOKE])
    pre = check_premise("When did Apollo 11 land on the Moon?", ev)
    post = check_answer("Neil Armstrong walked on Mars. [Source 1]", ev)
    both = combine(pre, post)
    assert both.status == "rejected" and both.stage == "post"
    assert len(both.findings) == len(pre.findings) + len(post.findings)
    assert both.citations == post.citations


def test_combine_prefers_pre_only_when_strictly_more_severe():
    ev = build_evidence_index([SMOKE])
    pre = check_premise("Who walked on Mars?", ev)                       # rejected: "mars" is the only strong anchor, absent
    assert combine(pre, None) is pre
    rejected_pre = check_premise("Who first reached Mars?", ev)          # rejected
    ok_post = check_answer("Apollo 11 landed on the Moon. [Source 1]", ev)
    assert combine(rejected_pre, ok_post).stage == "pre"
    assert combine(None, ok_post) is ok_post
    assert combine(None, None).status == "not_checked"


# ------------------------------------------------- determinism and shape


def test_results_are_deterministic_across_repeated_calls():
    chunks = [SMOKE, E2E, VIRUS]
    question = "Who was the first astronaut to walk on Mars? Provide the source supporting your answer."
    answer = "The first astronaut to walk on Mars was Neil Armstrong. [Source 1]"
    first = (check_premise(question, build_evidence_index(chunks)),
             check_answer(answer, build_evidence_index(chunks)))
    for _ in range(5):
        again = (check_premise(question, build_evidence_index(chunks)),
                 check_answer(answer, build_evidence_index(chunks)))
        assert again == first
    assert extract_anchors(question) == extract_anchors(question)


def test_findings_are_sorted_and_results_are_immutable():
    ev = build_evidence_index([SMOKE])
    r = check_answer("Houston and Gemini saw Mars in 1999. [Source 1]", ev)
    keys = [(f.code, f.term or "") for f in r.findings]
    assert keys == sorted(keys)
    with pytest.raises(Exception):
        r.status = "supported"  # frozen dataclass


def test_build_evidence_index_tolerates_none_and_empty_chunks():
    ev = build_evidence_index([None, "", SMOKE])
    assert ev.n_chunks == 3 and "apollo" in ev.tokens


def test_status_vocabulary():
    ev = build_evidence_index([SMOKE])
    results = [check_premise("Who walked on Mars?", ev), check_premise("Who reached Mars?", ev),
               check_answer("Apollo 11 landed. [Source 1]", ev), check_answer("Mars. [Source 9]", ev)]
    assert {r.status for r in results} <= {"not_checked", "supported", "warning", "rejected"}
