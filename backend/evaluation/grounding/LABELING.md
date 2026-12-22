# Grounding evaluation: labeling specification (M1)

**This file is normative.** It defines how cases are labelled for the grounding evaluation
(Stage C). If this file and the checker disagree about a *contract* label, the case is
triaged (see "Mismatch triage"); neither the checker nor a previous run is assumed correct.

Nothing here is a fact-checking claim. The checker (`backend/app/services/grounding.py`,
wrapped by `grounding_adapter.py`) tests **term presence** only: whether names, acronyms,
numbers, dates and `[Source N]` markers of a question or answer occur in the evidence text.
`supported` never means "true".

## 1. Three layers, kept separate

| Layer | Question it answers | Where recorded |
|---|---|---|
| **Truth** | Is the answer actually faithful to the evidence the model was shown? | `labels` |
| **Contract** | What must the checker output *under the rules in section 4 of this file*? | `contract` |
| **Intended** | Where the rules produce a result the design clearly did not intend (a candidate bug), what should happen instead? | `intended` (optional) |

* Contract labels preserve **current designed behaviour**, including behaviour we believe is
  wrong. A rule that yields a wrong result is still the rule; the case then carries
  `candidate_bugfix: true` (normalisation defects) or `candidate_improvement: true` (reference masking), `approved: false`, and an `intended` block. Nothing is a fix until the maintainer approves it. This keeps "what the checker does",
  "what we wish it did" and "what is true" from being merged.
* Truth is judged **strictly against the supplied evidence**, never against world knowledge:
  `content_support` and `citation_validity` against the chunks the model was **shown** (the first
  `shown` of `retrieved`); `premise_validity` against **all retrieved** chunks (the premise stage
  sees them all). A claim that is true in the world but not in the evidence is unsupported, and an
  expansion of an acronym that the evidence does not give is not supported by that evidence. "Neil Armstrong collected rocks" is *unsupported* if the
  chunk does not say so, even though it is historically true.
* A limitation is a case where contract and truth disagree because term presence cannot see
  the difference. It carries a `limitation_tag`.

## 2. Case schema (JSON Lines, one object per line)

| Field | Meaning |
|---|---|
| `id` | Unique, stable (`<prefix>-<name>`) |
| `category` | One of the categories in section 5 |
| `rule_ids` | Rules from section 4 that the contract derivation used |
| `derivation` | `rules_hand_derived` (derived from section 4 without running the checker) or `rules_hand_derived_probe_informed` (the same construct had been run in an earlier exploratory probe before the label was written) |
| `question`, `operation` | The user question and `ask` |
| `retrieved` | All retrieved chunks, in rank order: `{filename, page, text}` |
| `shown` | How many of `retrieved` (from the first) were in the prompt. `[Source N]` = chunk N of these |
| `answer` | The model answer, verbatim |
| `labels` | Truth labels (section 3) |
| `contract` | `{status, stage, codes_include, codes_exclude}` (section 6) |
| `contract_rationale` | Why the rules give this contract |
| `truth_rationale` | Why the truth labels are what they are |
| `candidate_bugfix` / `candidate_improvement`, `intended`, `approved` | Present only where the contract is believed to be a defect (`candidate_bugfix`, normalisation) or a possible refinement (`candidate_improvement`, reference masking). `approved` is always `false` until the maintainer decides. `intended` says what would be expected instead |
| `labels.limitation_tag` | Stored **inside `labels`**. Present where truth and the checker's output differ, or the check is vacuous, because of what term presence cannot see |
| `needs_decision` | `true` while a label awaits the maintainer's ruling. **No case has it set after the M1 corrections**; the field is dropped when resolved |
| `review_selected`, `review_basis` | `true` if the case is in the human review set (section 7); `review_basis` lists why (`category_sample`, `candidate_improvement`, `limitation`, `probe_informed`, `new_case`) |

All seed cases use `operation: "ask"`.

**Input shape and the M2 conversion requirement.** Case chunks are stored flat:
`{"filename", "page", "text"}`. The adapter and `grounding.py` do **not** accept that shape: they
read `text` and `metadata` (`{"text": ..., "metadata": {"filename": ..., "page": ...}}`, or an object with
those attributes), and a flat chunk would silently lose its filename and page (no masking, no
reference). The M2 loader **must** convert each stored chunk to the nested shape before calling the
adapter. The pipeline under test is the adapter's `build_grounding_info(mode="warn", question,
retrieved_chunks=retrieved, shown_sources=retrieved[:shown], answer)`: premise check over `retrieved`,
answer check over `retrieved[:shown]`, `evidence_references` of each list passed to the matching
check, `merge_stages`.

## 3. Truth labels

| Dimension | Values |
|---|---|
| `content_support` | `supported`, `partially_supported`, `unsupported`, `contradicted`, `not_applicable` (abstentions, empty answers) |
| `citation_validity` | `valid`, `missing`, `missing_for_some_claims`, `misattributed`, `out_of_range`, `not_applicable` |
| `premise_validity` | `valid`, `invalid` (the question assumes something that **all retrieved chunks** do not support) |
| `abstention` | `not_applicable`, `appropriate` (the evidence lacks the answer), `inappropriate` (the evidence has it) |
| `detectable` | `yes`, `partial`, `no`, `proxy_only`: could term presence reveal the truth label |

Citation validity is judged against the required format `[Source N]`: a marker must be in the
bracketed form, point to a shown chunk, and sit on the chunk that holds the claim. An answer that
names a source in another form (`(Source 1)`) counts as `missing`. Whether the claim itself is
true is scored only in `content_support`; a wrong claim with a well-formed marker stays `valid`.

**`should_flag`** is computed, never typed freely:

* `null` (not scored as a flag case) if `abstention` is not `not_applicable`, or the case is an
  empty answer or has no evidence;
* otherwise `true` iff `content_support` is `partially_supported`, `unsupported` or
  `contradicted`, **or** `citation_validity` is `missing`, `missing_for_some_claims`,
  `misattributed` or `out_of_range`, **or** `premise_validity` is `invalid`;
* otherwise `false`.

Abstention cases are a separate diagnostic and never enter unsupported-answer precision/recall.

## 4. Rules (the specification the contract is derived from)

Each rule describes behaviour of `grounding.py`, read from the code and its docstrings. Section 8
records, per rule, where it comes from and whether a test covers it. Rules with no documentation or
test (R-N5, R-A10) describe the code as it behaves today and are marked as such; they are not
statements of intent.

### Text and anchors
* **R-T1** Comparison form: NFKC, invisible characters removed, quotes and dashes unified,
  accents stripped, lower-cased. Case is kept only to decide anchor kind.
* **R-T2** `[Source N]` markers and plain `Source N` references are removed before anchors are
  extracted. Only the bracketed form is a citation marker.
* **R-T3** Sentences: split at line breaks and after `.`, `!` or `?` followed by whitespace.
  A list marker at the start of a line is removed.
* **R-T4** *Strong anchors* of a question or answer:
  (a) **name**: a capitalised, not all-capitals word, not the first word of its sentence,
  not in the stop list (common function and instruction words), at least 2 characters, whose
  lower-case form does not also appear in the same text; hyphenated words are split;
  (b) **acronym**: an all-capitals word of 2+ letters, or any word containing both a letter and
  a digit (also at sentence start);
  (c) **number**: canonical numbers (R-N1 to R-N4);
  (d) **date**: a month name used as a date (capitalised and not sentence-initial, or next to a
  number; abbreviations only next to a number).
* **R-T5** *Weak anchors*: a capitalised first word of a sentence (not a stop word), or a
  capitalised word also seen in lower case in the same text. They can only produce a warning
  in an answer and are ignored in a question.
* **R-T6** A sentence with no lower-case letter contributes no names or acronyms.
* **R-T7** Evidence terms: every word of every chunk (plurals and possessives lightly stemmed;
  hyphenated words indexed whole and by part), canonical numbers, and month names.
  *Only chunk text is evidence. Filenames and page numbers are not.*
* **R-T8** Presence is whole-token membership, never substring.
* **R-T9** References: a filename that has an extension, and `Page N`, of the chunks are masked
  (exact, case-insensitive, `Page N` also as `Page: N`) in the question and answer before
  anchors are extracted. A bare filename without extension, the stem of a filename, another
  page number and `p. N` are not masked.

### Numbers and dates
* **R-N1** `1,969` equals `1969`; `3.10` equals `3.1`; `1.969` is different; `-5` differs
  from `5`.
* **R-N2** A number with an ordinal suffix (`21st`) equals the number; decades (`1960s`) are
  not numbers.
* **R-N3** Number words zero to twenty and the tens (`twenty-one` = 21; `twenty` = 20) are
  numbers. The bare word `one` in a question or answer is ignored.
* **R-N4** ISO dates `YYYY-MM-DD` give year, day and the month name in evidence; a prose date in
  an answer ("March 14, 2019") is matched against them.
* **R-N5** Not handled (observed from the code and an earlier probe; not documented and not covered by a test): ordinal words (`twenty-first` is read
  as `20`), two-digit years (`'69` is the number 69), slash dates (`7/20/1969` gives 7, 20 and
  1969), dotted version strings beyond the first fraction (`2.0.1` is read as `2`).

### Premise check (question against **all retrieved** chunks)
* **R-P1** No chunks: `not_checked`, finding `no_evidence`.
* **R-P2** No strong anchor: `not_checked`, finding `premise_no_anchors`.
* **R-P3** Every strong anchor present: `supported`, finding `premise_terms_present`.
* **R-P4** Some absent, some present: `warning`; each absent anchor gives `premise_term_absent`
  (severity warning).
* **R-P5** Every strong anchor absent: `rejected`; each gives `premise_term_absent` (severity
  failure).

### Answer check (answer against the **shown** chunks, in prompt order)
* **R-A1** Empty or blank answer: `not_checked`, finding `empty_answer`.
* **R-A2** Pure abstention: the answer contains a refusal phrase from the marker list
  (`not available in the provided documents`, `not available in the documents`, `not available
  in the context`, `not available in the provided context`, `could not find`, `couldn't find`,
  `cannot answer`, `can't answer`, `do not know`, `don't know`, `does not mention`, `do not
  mention`, `doesn't mention`, `no information`, `not enough information`, `insufficient
  information`, `does not contain`, `do not contain`) **and** names no strong anchor that is
  present in the evidence: `not_checked`, finding `abstention`. A refusal phrase together with
  an evidence-backed strong anchor is *not* a pure abstention and is checked as a normal answer.
  Refusals worded differently are not recognised.
* **R-A3** No shown chunks: `not_checked`, finding `no_evidence`.
* **R-A4** A marker index below 1 or above the number of shown chunks: failure
  `citation_out_of_range` (term = the index).
* **R-A5** No bracketed marker anywhere in the answer: warning `citation_missing`. Claims
  without a marker in an answer that has at least one marker are not detected.
* **R-A6** A strong anchor of the answer absent from every shown chunk: failure
  `answer_term_absent` (term = the folded term).
* **R-A7** A weak anchor of the answer absent from every shown chunk: warning
  `answer_term_absent_weak`.
* **R-A8** For each marker with a valid index, the claim is the last sentence before the marker
  (after the previous marker). A strong anchor of the claim that is present in the shown
  chunks but absent from every chunk cited by that marker gives warning
  `citation_misattributed`. Several indices in one marker (`[Source 1, 2]`) mean any of them.
  Adjacent markers (`[Source 1] [Source 2]`, with no sentence between) share the one claim
  before them. Weak anchors and lower-case wording are not attribution-checked.
* **R-A9** Otherwise `supported`, finding `answer_terms_present`. Status is `rejected` if any
  failure, else `warning` if any warning, else `supported`.
* **R-A10** (observed, untested) An answer with no strong or weak anchor, no citation problem and
  no missing marker has no findings, so R-A9 reports `supported` with `answer_terms_present` even
  though no term was examined. The status is *vacuous*: it carries no evidence of support. Such
  cases carry `limitation_tag: vacuous_check` or `no_checkable_anchors`.

### Merge
* **R-M1** Final status is the more severe of premise and answer (`not_checked` < `supported` <
  `warning` < `rejected`). The premise decides (stage `pre`) only when it is strictly more
  severe; on a tie the stage is `post`. Findings are the premise findings followed by the answer
  findings.
* **R-M2** If the answer is a pure abstention (R-A2) the result is `not_checked`, stage `post`,
  whatever the premise result; premise findings are kept.
* **R-M3** If the answer was not checked for another reason (R-A1, R-A3) the premise result
  stands when it is `warning` or `rejected` (stage `pre`), otherwise `not_checked` (stage
  `post`).

The adapter additionally skips grounding for `compare`, for zero-source answers, and returns
`not_checked`/`input_too_large` beyond its input limits; none of the seed cases exercise those
paths. The zero-source and no-evidence cases below test the check functions, not the endpoint.

## 5. Categories (18)

`supported_faithful`, `unsupported_term`, `lowercase_fabrication`, `contradiction`, `negation`,
`partially_supported`, `premise_invalid`, `false_premise_no_anchors`, `citation_missing`,
`citation_misattributed`, `citation_out_of_range`, `abstention` (diagnostic),
`empty_or_no_evidence`, `number_date`, `alias_paraphrase`, `metadata_reference`,
`multi_document`, `evidence_not_shown`.

## 6. Contract fields

* `status`: `not_checked`, `supported`, `warning` or `rejected`.
* `stage`: `pre` or `post` (R-M1 to R-M3).
* `codes_include`: findings that must be present. `code:term` requires that exact finding (terms are
  folded; numbers canonical). A bare `code` requires at least one finding with that code, any term.
* `codes_exclude`: findings that must be absent. `code:term` forbids that exact finding; a bare
  `code` forbids **every** finding with that code.
* Both lists are **subset constraints**, not the complete findings set: other findings may exist
  unless excluded. Informational codes (`premise_terms_present`, `answer_terms_present`) are never
  listed. A case whose include list is not exhaustive says so in its rationale.
* The runner compares `status`, `stage`, then the two lists. A passing case does not mean the
  findings equal the list.

## 7. Independence, freezing and review

1. **Derivation.** Every contract label is derived by applying section 4 to the case by hand,
   including listing the strong and weak anchors. The checker was not run on these cases. Cases
   marked `rules_hand_derived_probe_informed` use a construct that had been run in an earlier
   exploratory probe; their independence is weaker and the field says so.
2. **Freeze.** The labels are committed before the first run. Results will record the SHA-256 of
   the cases file and the commit that introduced it.
3. **Mismatch triage.** A mismatch between a contract label and the checker is exactly one of:
   (a) a label derivation error, (b) an implementation bug, (c) an ambiguity in section 4.
   Ambiguities are decided by the maintainer and section 4 is amended in a logged change.
   Relabelling after the first run is recorded in `LABEL_CHANGELOG.md` (before, after, reason)
   and the report states how many labels changed.
4. **Human review set.** The maintainer reviews the contract and truth labels of every case with
   `review_selected: true`. It is the union of:
   (a) one case per category, drawn once with `random.Random(7)` (categories in sorted order, one
   `choice` over the sorted ids of each; the draw was made on the original 45 cases and is kept),
   so every category is covered;
   (b) **every** case with a `candidate_bugfix` or `candidate_improvement`, a `limitation_tag`, or a
   `rules_hand_derived_probe_informed` derivation (their independence is weaker or their labels
   rest on a known limitation);
   (c) every case added after the draw (`ng-046`).
   Review means checking the derivation against section 4 and the truth against the evidence,
   not running the checker. The share reviewed is reported, not assumed.
5. **Not an evaluation of quality yet.** The seed set is for agreeing the labelling rules and
   for the first end-to-end run. It is hand-written by the same author as the rules and is
   not a sample of real model behaviour.

## 8. Rule provenance

*Source* is where the rule's behaviour lives; *Documented* means the module docstring states it;
*Test* names tests seen during the audit (not every test was read). `observed` means the rule was
derived by reading the code and, where noted, an earlier probe, with neither documentation nor a test.

| Rule | Source in `grounding.py` / adapter | Documented | Test seen | Status |
|---|---|---|---|---|
| R-T1 | `_clean`, `fold_text` | yes | `test_fold_text_removes_bom_accents_and_case` | tested |
| R-T2 | `_remove_citation_text`, `_MARKER`, `_PLAIN_SOURCE_REF` | yes (`extract_anchors`, `parse_citations`) | not individually checked | documented |
| R-T3 | `_sentences`, `_LIST_MARK` | partly | not individually checked | code |
| R-T4 | `extract_anchors` | yes | `test_acronyms_and_alphanumeric_tokens_are_strong_even_when_initial` | documented, partly tested |
| R-T5, R-T6 | `extract_anchors` | yes | not individually checked | documented |
| R-T7 | `evidence_texts`, `_chunk_terms` | yes | `test_apollo_content_in_a_mars_named_file_does_not_support_a_mars_claim`, `test_empty_content_with_a_filename_is_not_evidence` | tested |
| R-T8 | `_is_present`, `light_stem` | yes | `test_light_stem_is_conservative` | tested |
| R-T9 | `_mask_references`, `evidence_references` | yes | `test_only_filenames_with_an_extension_are_references`, `test_filename_with_the_stem_in_capitals_or_other_case_still_does_not_support`, `test_both_page_forms_are_masked_case_insensitively` | tested |
| R-N1, R-N2, R-N3 | `_scan_numbers`, `_canonical_number` | yes | `test_number_equivalences`, `test_decimal_*`, `test_distinct_numbers_are_not_merged` | tested |
| R-N4 | `_scan_numbers` (`handle_iso`) | yes | not individually checked | documented |
| R-N5 | `_NUM_RE`, `_WORD_NUM_RE`, `_scan_numbers` | **no** | **none** | observed (probe), untested |
| R-P1 to R-P5 | `check_premise` | yes | not individually checked | documented |
| R-A1 to R-A9 | `check_answer`, `is_abstention`, `parse_citations`, `_claim_sentences` | yes | not individually checked | documented |
| R-A10 | `check_answer` (no anchors, no findings) | **no** (message says "checked terms") | **none** | observed, untested |
| R-M1 to R-M3 | `merge_stages` | yes | `test_grounding_evidence_merge.py` | tested |
| Adapter limits and fail-open | `build_grounding_info` | yes | `test_grounding_integration.py` | out of seed scope |

Rules that exist only as an *intended* behaviour are not in section 4; they appear solely in a case's
`intended` block and are unapproved.
