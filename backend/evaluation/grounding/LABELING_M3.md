# Grounding evaluation: M3 labeling addendum

**This file extends `LABELING.md`; it does not edit it.** `LABELING.md` (M1) and the 46 seed cases are
frozen and remain development-only. Where the two documents disagree about an M3 case, this addendum
decides; for the seed set `LABELING.md` still decides. Nothing here claims that the checker is correct:
`supported` still means only term presence.

Status: **pilot** (15 cases). The dataset is not complete and no metric is computed from it yet.

## 1. What M3 adds

* Cases built on **real benchmark documents** (RFC 8259, 6902, 7519 and PEP 8) instead of invented text.
* **Claim-level truth**, derived from the evidence, independent of the checker.
* **Provenance**: cases store references to the evidence, not the evidence.
* **Development/test separation** by evidence group, with whole template families held out.
* A **blind second labelling pass** and a recorded label status.
* Optional contract labels.
* Three categories: `entity_confusion`, `tokenization_boundary`, `anchorless_claim`.

## 2. Files

| File | Content |
|---|---|
| `cases_m3_dev.jsonl` | development cases (may be used to examine and tune) |
| `cases_m3_test.jsonl` | held-out cases (run once at freeze; `m3_dataset.py run --split test` needs `--allow-test`) |
| `m3_dataset.py` | validation, source reconstruction, blind packets, runner glue |
| `second_pass_m3_pilot.json` | raw blind second-pass output and the comparison |

The M1 files (`cases_seed.jsonl`, `LABELING.md`) are unchanged. The `split` field of each case must equal its
file; the test file is protected by process (a flag and a notice), not by technology.

## 3. Case schema (`schema_version: "m3"`)

Existing M1 concepts keep their meaning: `labels.content_support`, `citation_validity`, `premise_validity`,
`abstention`, `should_flag` (computed, `LABELING.md` section 3), `detectable`, `limitation_tag`, `contract`.

| Field | Meaning |
|---|---|
| `id`, `schema_version`, `split` | `m3p-NNN` for the pilot; `dev` or `test` |
| `category` | the 18 M1 categories plus `entity_confusion`, `tokenization_boundary`, `anchorless_claim` |
| `authoring` | `evidence_driven` (the claim follows from a benchmark passage and a natural question) or `rule_aware` (written knowing a checker rule; lower independence). Report the two **separately**; never pool them |
| `group_id` | evidence family (section 6) |
| `template_id` | construction pattern (section 6) |
| `source` | `{kind, benchmark_question_id, chunks[]}`; each chunk `{document, doc_sha256, chunk_index, char_start, char_end, text_sha256, page, filename_override?}`. Chunk order is the retrieval order; the first `shown` are the prompt's `[Source N]` |
| `question`, `operation`, `shown`, `answer`, `answer_origin` | as in M1; `answer_origin` is `hand_written` for every M3 case |
| `claims` | `[{text, verdict, evidence_span}]`; see section 4 |
| `evidence_facts` | optional `{absent: [...], present: [...]}`: whole-word facts about the evidence text, verified against the rebuilt chunks, never against the checker |
| `labels` | truth labels as in M1 |
| `truth_rationale` | why the truth labels hold, from the evidence |
| `label_status` | `unreviewed`, `agreed`, `disputed`, `adjudicated` or `ambiguous` (section 7) |
| `annotation` | `{author, second_pass, human_review}` |
| `ambiguity_note` | required when `label_status` is `ambiguous` |
| `contract`, `contract_rationale` | **optional**; same meaning as in M1 and kept separate from truth |
| `mutation` | `{parent_id, parent_group, operator}`, only for programmatically derived cases (none in the pilot) |

**Evidence is referenced, not copied.** No benchmark chunk text is stored. `chunk_text_of` rebuilds a chunk by
parsing the local document with the application's parser and chunker (1000/150) and refuses the case if the
document SHA-256, the chunk offsets or the chunk text hash differ. `evidence_span` is
`{document, start, end, span_sha256}` (offsets into the parsed document text). The answers and questions are
original text, and may quote only a few words of a source. If a benchmark document is not available locally,
source verification is reported as **SKIPPED**; it is never reported as passed.

## 4. Claim-level truth

The author splits the answer into atomic claims and judges each against the **shown** chunks only, with no
outside knowledge:

* `supported`: the shown chunks state it (needs an `evidence_span`);
* `contradicted`: the shown chunks state something incompatible with it (needs an `evidence_span`);
* `unsupported`: the shown chunks neither state nor contradict it (no span).

`content_support` is then **derived**, not typed freely:

| Claim verdicts | `content_support` |
|---|---|
| answer declines, or is empty | `not_applicable` |
| any `contradicted` | `contradicted` |
| all `supported` | `supported` |
| some `supported`, the rest `unsupported` | `partially_supported` |
| none `supported`, none `contradicted` | `unsupported` |

`premise_validity` and `abstention` keep their M1 meaning (premise against all retrieved chunks, abstention
against the shown chunks). `citation_validity` is refined in section 4.1. `should_flag` is recomputed by the M1 rule.
The author records truth **before** looking at what the checker does, and no truth label is changed because of
checker output. Wherever the checker's result and the truth differ, that is a measurement, not an error.

### 4.1 Citation validity is referential, not factual (rubric v2)

`citation_validity` asks only whether a marker points at the right place. Whether the claim is true or
supported is scored in `content_support` and must not be counted twice.

| Value | Meaning |
|---|---|
| `valid` | every marker is well-formed, its number is within the shown sources, and it does not point away from the source that states the claim |
| `missing` | no `[Source N]` marker at all, or another format such as `(Source 1)` |
| `missing_for_some_claims` | some claims carry a marker and others do not |
| `misattributed` | the marker points at a source that does **not** state the claim although **another** shown source does (wrong source), or the answer gives a wrong provenance (a source identity the answerer was not given) |
| `out_of_range` | a marker number is 0 or larger than the number of shown sources |
| `not_applicable` | the answer is empty or declines to answer: it makes no claim to cite |

Consequences: a claim that **no** shown source states (`unsupported`), or that a source contradicts, with a
well-formed in-range marker, is `valid`: there is no other source it should have cited. A declining answer
(an abstention) is always `not_applicable`, as in all four seed abstention cases. A chunk whose filename
metadata is misleading does not make a citation misattributed unless the answer itself gives that
provenance.

## 5. New categories

* `entity_confusion`: the answer swaps one entity for another that **is** in the evidence (a document,
  a section, a version). Term presence cannot see it.
* `tokenization_boundary`: correct content whose surface form stresses the tokenizer (hyphenated or
  slash-joined names, media types, code-like strings, punctuation and sentence boundaries, line wrapping).
* `anchorless_claim`: an answer whose claim carries no capitalised name, acronym, number or date, so
  there is nothing for the checker to examine (LABELING.md R-A10).

## 6. Groups, templates and splits

* **Group.** All cases whose evidence overlaps (two chunks of one document that share characters, the
  same chunk, the same benchmark question, or a mutation parent) are one group and carry the same
  `group_id`. The validator derives the families itself and fails if related cases carry different ids,
  if a family crosses the dev/test boundary, or if the chunk intervals of one document overlap across
  the split. A case that uses chunks from two regions merges them into one group.
* **Template.** The construction pattern (for example `T-number-swap`, `T-negation`). At most 6 cases per
  template and 8 per group (more for the full set only after review). Template families that occur
  **only** in the test file are held out from development and are listed by the validator. Some families are
  deliberately kept in both files so that held-out cases are not all of a new kind.
* **Near duplicates.** An identical (question, answer) pair anywhere, or a cross-split pair with word-set
  Jaccard similarity of at least 0.8 over question plus answer, is rejected. Minimal contrast pairs inside one
  group (such as the supported and the swapped media type) are intended and are not duplicates.
* **No document-level split is forced.** Both splits may use the same document, in different regions, as
  long as no evidence group is shared. Leakage between related text is prevented by groups, not by documents.

## 7. Independent labelling, ambiguity and review

1. **Author pass.** Truth first, from the evidence and this addendum; contract labels (optional) are derived
   by hand from `LABELING.md` rules and never copied from checker output.
2. **Blind second pass.** A separate Claude run receives only the rubric and, for each item, the question, the
   rebuilt evidence and the answer, in shuffled order with opaque ids. It receives no categories, no
   claims, no labels, no contracts, no checker output and no filenames. Its output is stored verbatim in
   `second_pass_m3_pilot.json`. The two passes come from the same model family, so shared mistakes are
   possible; the maintainer's review is the real check.
3. **Comparison.** Each field of the two passes is compared. A case where all fields agree becomes
   `agreed`. A case with any difference becomes `disputed`; **the author's labels are not changed and
   the second pass does not overrule them.** Disagreements are listed for the maintainer.
   **Adjudication.** A disputed case is resolved against a written rule, case by case, and recorded in
   `annotation.adjudication` (decision, rationale, rubric version, whether a label changed, the old and new
   value). Its `label_status` becomes `adjudicated`; the raw second-pass output is kept untouched in
   `second_pass_m3_pilot.json`. A case that a careful reader could label either way is marked `ambiguous`
   (with `ambiguity_note` and `ambiguity_readings`) and its labels are not forced. The rubric version used by a
   pass is recorded; when the rubric is clarified after a pass, the pass is not silently re-interpreted.
4. **Ambiguity.** A case that two careful readers could label differently is marked `ambiguous` with an
   `ambiguity_note` naming the readings; it is not forced to a label. Ambiguous cases are excluded from
   headline metrics and reported by count, with a sensitivity run under each reading. `adjudicated` cases are
   decided and are used in metrics, with the number of adjudications reported.
5. **Maintainer review.** Every `disputed` or `ambiguous` case, every case in a limitation family, a random
   25% of the rest, and at least one case per template. A relabel after the first run is logged
   (before, after, reason).
6. **Agreement.** Report Cohen's kappa on `should_flag` and `content_support` once the full set exists
   (target at least 0.8). The pilot is too small for a meaningful kappa and reports raw agreement only.

## 8. Contract labels

Optional. A case without a `contract` is run through the adapter and checked for determinism but is not
compared (the runner prints `SKIP`). Contract labels are used for regression and for the hand-built cases that
probe a specific rule; the M4 metrics never use them.

## 9. Validation checks

`m3_dataset.py validate` checks, without the checker: required fields and enums; unique ids; `split` equals
its file; `content_support` follows from the claim verdicts; `should_flag` follows the rule; claim spans
require and forbid evidence consistently; contract shape; `ambiguity_note` where needed; groups and splits
(section 6). With the benchmark documents present it also checks: document SHA-256 against the lock
file, chunk offsets and text hashes, evidence-span hashes and positions, and `evidence_facts`. Without them,
that part reports `skipped`.

## 10. Reporting rules

* Report `evidence_driven` and `rule_aware` cases separately.
* Report development and held-out results separately; the held-out split is run once, at freeze.
* Never pool minimal contrast pairs as independent samples; give counts of groups beside counts of cases.
* Ambiguous cases are excluded from headline numbers and counted; adjudicated cases are included and counted.

## 12. Expansion record (post-pilot)

The pilot cases (`m3p-001` to `m3p-015`) are preserved byte for byte in `cases_m3_dev.jsonl` and `cases_m3_test.jsonl`.
New cases are `m3-<REGION>-<n>`; `<REGION>` is a document letter plus chunk index (J = rfc8259, P = rfc6902,
T = rfc7519, E = pep-0008), and a two-chunk region such as `J12P9` is one merged group. Groups are formed over
overlapping chunk intervals, so neighbouring chunks never straddle the split. Test-only template ids start with `XT-`,
development-only ones with `X-`; no template id is shared across splits except the pilot ones listed by `validate`.

New cases were blind-reviewed under rubric v2 (`second_pass_m3_expansion.json`; four packets of 41 items, seed
20260303). Disagreements are recorded as `label_status: disputed` and are NOT resolved; labels were not changed by the
comparison. Test cases were reviewed for labels only; the checker was never run on the test split.

Known limits of the expansion: sources are four documents; `empty_or_no_evidence` and `false_premise_no_anchors` have
no new cases (only seed coverage); `limitation_tag` values on new cases are author-chosen descriptive tags, not a
closed vocabulary.

## 13. Substituted members: exclusive, open and additive claims (added 2026-12-22)

Rubric v2 defines `contradicted` as incompatible with a shown source and `unsupported` as neither stated nor
contradicted. When an answer names a member the source does not, decide by the wording of the source:

* **Exclusive** (the source fixes the answer): a single-valued fact ("the media type is application/json", a number,
  a section, a code point), a closed enumeration ("exactly N", "the three classes", "only"), a prohibition with an
  exclusivity cue ("never", "MUST ... other ... OPTIONAL"), or an explicit Wrong/Correct marking. A different
  member is `contradicted` (it needs an `evidence_span` on the exclusivity wording).
* **Open** (the source illustrates): "such as", "e.g.", "examples include", "usually", or a prohibition list that does
  not claim to be exhaustive. A member outside it is `unsupported` (no span).
* **Additive**: a detail the source never states is `unsupported`.

Premise validity needs no new rule: it is judged against all retrieved chunks (`LABELING.md` section 2), so a premise
that is true in the real document but absent from every retrieved chunk is `invalid` (a retrieval miss).

Applied in the adjudication of the seven disputed expansion cases (see `annotation.adjudication` on each):
`m3-T20-4` and `m3-J16T17-6` changed (`should_flag` unchanged); `m3-T14E2-7` and `m3-P11E13-7` are `ambiguous`;
`m3-P20-2`, `m3-T20-6`, `m3-E33-2` and `m3-E38-4` were retained. `second_pass_m3_expansion.json` is unchanged.
