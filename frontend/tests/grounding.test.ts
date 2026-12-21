// Run with: npm test  (compiles this file and the helper to plain JavaScript first, so it works on Node 20 and later)
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  GROUNDING_DISCLAIMER, citationChips, describeFinding, findingGroup, formatLatency, groupFindings, modeLabel,
  normalizeGrounding, notCheckedReason, statusPresentation,
} from '../src/utils/grounding.ts'

const base = { status: 'supported', mode: 'warn', stage: 'post', findings: [], cited_sources: [], invalid_citations: [] }
const norm = (o: object) => normalizeGrounding({ ...base, ...o })!

// ------------------------------------------------------------------ normalisation / compatibility

test('legacy and empty data produce no grounding', () => {
  for (const v of [undefined, null, 'supported', 42, true, [], [1, 2]]) assert.equal(normalizeGrounding(v), null)
  assert.equal(normalizeGrounding({})?.status, 'unknown')                    // an object with nothing usable
})

test('a full response is normalised', () => {
  const g = normalizeGrounding({
    status: 'rejected', mode: 'warn', stage: 'pre', abstained: false, answer_replaced: false, original_answer: null,
    latency_ms: 12.5, note: 'x', cited_sources: [3, 1, 3], invalid_citations: [4],
    findings: [{ code: 'premise_term_absent', severity: 'failure', term: 'mars', detail: 'd' }],
  })!
  assert.equal(g.status, 'rejected')
  assert.equal(g.mode, 'warn')
  assert.deepEqual(g.citedSources, [1, 3])                                   // sorted, de-duplicated
  assert.deepEqual(g.invalidCitations, [4])
  assert.equal(g.latencyMs, 12.5)
  assert.deepEqual(g.findings, [{ code: 'premise_term_absent', severity: 'failure', term: 'mars', detail: 'd' }])
})

test('partial data uses safe defaults', () => {
  const g = normalizeGrounding({ status: 'warning', mode: 'enforce' })!
  assert.deepEqual([g.findings, g.citedSources, g.invalidCitations, g.abstained, g.latencyMs], [[], [], [], false, null])
})

test('malformed fields never throw and are dropped', () => {
  const g = normalizeGrounding({
    status: 'banana', mode: 7, latency_ms: 'fast', abstained: 'yes', cited_sources: 'nope', invalid_citations: [1.5, -2, 'x', null, 2],
    findings: ['x', null, { code: 5 }, { code: '' }, { code: 'a', severity: 'loud', term: 9, detail: {} }, { code: 'ok', severity: 'warning' }],
  })!
  assert.equal(g.status, 'unknown')
  assert.equal(g.mode, null)
  assert.equal(g.latencyMs, null)
  assert.equal(g.abstained, false)
  assert.deepEqual(g.citedSources, [])
  assert.deepEqual(g.invalidCitations, [2])
  assert.deepEqual(g.findings, [
    { code: 'a', severity: 'info', term: null, detail: '' },
    { code: 'ok', severity: 'warning', term: null, detail: '' },
  ])
})

test('latency must be a finite number and the finding list is capped', () => {
  assert.equal(norm({ latency_ms: Infinity }).latencyMs, null)
  assert.equal(norm({ latency_ms: NaN }).latencyMs, null)
  const many = Array.from({ length: 500 }, () => ({ code: 'x', severity: 'info', detail: '' }))
  assert.equal(norm({ findings: many }).findings.length, 50)
})

test('unknown future values do not break anything', () => {
  const g = norm({ status: 'quarantined', mode: 'strict', findings: [{ code: 'future_code', severity: 'catastrophic', detail: 'Something new' }] })
  assert.equal(g.status, 'unknown')
  assert.equal(statusPresentation(g.status).tone, 'neutral')
  assert.equal(modeLabel(g.mode), 'strict')
  assert.equal(describeFinding(g.findings[0]).text, 'Something new')           // falls back to the backend detail
  assert.equal(groupFindings(g.findings).general.length, 1)
})

// ------------------------------------------------------------------------------------- statuses

test('all four statuses have distinct, honest labels', () => {
  const all = (['supported', 'warning', 'rejected', 'not_checked'] as const).map(s => statusPresentation(s))
  assert.deepEqual(all.map(s => s.tone), ['good', 'caution', 'bad', 'neutral'])
  assert.equal(new Set(all.map(s => s.label)).size, 4)
  assert.deepEqual(all.map(s => s.label), ['Terms found in sources', 'Evidence needs review', 'Evidence check failed', 'Not checked'])
})

test('warning and rejected summaries stay neutral about the cause', () => {
  const warning = statusPresentation('warning').summary
  const rejected = statusPresentation('rejected').summary
  assert.match(warning, /^Evidence needs review\./)
  assert.match(rejected, /^Evidence check failed\./)
  // A warning may come from the question alone, and a rejection may be a bad citation only.
  assert.doesNotMatch(warning, /\banswer\b/i)
  assert.doesNotMatch(rejected, /do(es)? not appear|not found|missing|key terms/i)
  // The pill labels are neutral about the cause too; supported and not_checked keep their labels.
  assert.equal(statusPresentation('warning').label, 'Evidence needs review')
  assert.equal(statusPresentation('rejected').label, 'Evidence check failed')
  assert.equal(statusPresentation('supported').label, 'Terms found in sources')
  assert.equal(statusPresentation('not_checked').label, 'Not checked')
})

test('no wording claims that an answer is verified or true', () => {
  const texts = [
    ...(['supported', 'warning', 'rejected', 'not_checked', 'unknown'] as const).flatMap(s => {
      const p = statusPresentation(s)
      return [p.label, p.summary]
    }),
  ]
  for (const t of texts) assert.doesNotMatch(t, /\b(verified|fact[- ]?check(ed)?|correct|accurate|true|trusted|confirmed)\b/i, t)
  assert.match(GROUNDING_DISCLAIMER, /do not verify that an answer is true/)
})

// ---------------------------------------------------------------------------------- not_checked

test('not_checked reasons are specific', () => {
  const reason = (code: string, extra: object = {}) =>
    notCheckedReason(norm({ status: 'not_checked', findings: [{ code, severity: 'info', detail: '' }], ...extra }))
  assert.match(reason('abstention'), /declined to answer/)
  assert.match(notCheckedReason(norm({ status: 'not_checked', abstained: true })), /declined to answer/)
  assert.match(reason('input_too_large'), /too large/)
  assert.match(reason('grounding_error'), /could not be completed/)
  assert.match(reason('empty_answer'), /empty/)
  assert.match(reason('no_evidence'), /no retrieved text/)
  assert.match(reason('premise_no_anchors'), /no names, numbers or dates/)
  assert.match(notCheckedReason(norm({ status: 'not_checked' })), /Nothing in the answer could be checked/)
})

test('an error result never exposes technical text', () => {
  const g = norm({ status: 'not_checked', findings: [{ code: 'grounding_error', severity: 'info', detail: 'The grounding check could not be completed.' }] })
  const shown = [notCheckedReason(g), ...groupFindings(g.findings).general.map(f => f.text)].join(' ')
  assert.doesNotMatch(shown, /traceback|exception|error:/i)
})

// ------------------------------------------------------------------------------------ findings

test('findings are grouped by code without inventing statuses', () => {
  assert.equal(findingGroup('premise_term_absent'), 'question')
  assert.equal(findingGroup('premise_terms_present'), 'question')
  for (const c of ['answer_term_absent', 'answer_term_absent_weak', 'answer_terms_present', 'citation_missing',
    'citation_misattributed', 'citation_out_of_range', 'abstention', 'empty_answer']) assert.equal(findingGroup(c), 'answer', c)
  for (const c of ['no_evidence', 'input_too_large', 'grounding_error', 'something_new']) assert.equal(findingGroup(c), 'general', c)
  const grouped = groupFindings([
    { code: 'premise_term_absent', severity: 'failure', term: 'mars', detail: '' },
    { code: 'answer_term_absent', severity: 'failure', term: 'armstrong', detail: '' },
    { code: 'no_evidence', severity: 'info', detail: '' },
  ])
  assert.deepEqual(Object.keys(grouped), ['question', 'answer', 'general'])
  assert.deepEqual([grouped.question.length, grouped.answer.length, grouped.general.length], [1, 1, 1])
})

test('finding text names the term and keeps severity', () => {
  const d = describeFinding({ code: 'premise_term_absent', severity: 'failure', term: 'mars', detail: 'ignored' })
  assert.equal(d.severity, 'failure')
  assert.equal(d.text, '"mars" from the question does not appear in the retrieved text.')
  assert.match(describeFinding({ code: 'citation_out_of_range', severity: 'failure', term: '4', detail: '' }).text, /Source 4/)
  assert.match(describeFinding({ code: 'answer_term_absent', severity: 'failure', detail: '' }).text, /A term in the answer/)
})

test('empty findings group to nothing', () => {
  assert.deepEqual(groupFindings([]), { question: [], answer: [], general: [] })
})

test('terms are passed through as plain text (the UI escapes them)', () => {
  const d = describeFinding({ code: 'answer_term_absent', severity: 'failure', term: '<img src=x onerror=alert(1)>', detail: '' })
  assert.ok(d.text.includes('<img'))                                          // untouched here; React renders it as text
})

// -------------------------------------------------------------------------------------- citations

test('citation chips split linkable, unlinkable and invalid indices', () => {
  const g = norm({ cited_sources: [1, 3, 5], invalid_citations: [0, 9] })
  assert.deepEqual(citationChips(g, 3), { linked: [1, 3], unlinked: [5], invalid: [0, 9] })
  assert.deepEqual(citationChips(g, 0), { linked: [], unlinked: [1, 3, 5], invalid: [0, 9] })   // no source cards shown
  assert.deepEqual(citationChips(g, NaN), { linked: [], unlinked: [1, 3, 5], invalid: [0, 9] })
  assert.deepEqual(citationChips(norm({}), 3), { linked: [], unlinked: [], invalid: [] })
})

// ------------------------------------------------------------------------------------- mode / misc

test('mode labels', () => {
  assert.equal(modeLabel('warn'), 'Warn')
  assert.equal(modeLabel('enforce'), 'Enforce (not active yet)')
  assert.equal(modeLabel(null), null)
  assert.equal(modeLabel(''), null)
})

test('latency formatting', () => {
  assert.equal(formatLatency(null), null)
  assert.equal(formatLatency(-1), null)
  assert.equal(formatLatency(3.14159), '3.1 ms')
  assert.equal(formatLatency(44.4), '44 ms')
})

test('the answer is never part of the grounding helpers (it cannot be replaced or hidden)', () => {
  const g = norm({ status: 'rejected', answer_replaced: true, original_answer: 'secret original' })
  assert.ok(!('originalAnswer' in g) && !('answerReplaced' in g))
})
