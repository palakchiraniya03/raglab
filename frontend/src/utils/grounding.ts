// Pure helpers for presenting the backend's grounding result (no React, no DOM).
//
// The grounding checks only look for names, numbers, dates and citation markers in the retrieved
// text. Nothing here may suggest that an answer has been fact-checked. Every function accepts
// partial, null or unknown data (older responses, saved chats, future backend versions).
//
// This file must stay free of imports other than types: the tests compile it (and nothing else)
// to plain JavaScript with `tsc -p tsconfig.test.json` and run the output with `node --test`.

export type GroundingStatus = 'not_checked' | 'supported' | 'warning' | 'rejected'
export type FindingSeverity = 'info' | 'warning' | 'failure'

export interface GroundingFinding {
  code: string
  severity: FindingSeverity
  term?: string | null
  detail: string
}

// The response shape. Everything except `status` and `mode` may be missing in older data.
export interface GroundingInfo {
  status: GroundingStatus
  mode: 'warn' | 'enforce'
  stage?: 'pre' | 'post' | null
  findings?: GroundingFinding[]
  cited_sources?: number[]
  invalid_citations?: number[]
  abstained?: boolean
  answer_replaced?: boolean
  original_answer?: string | null
  latency_ms?: number | null
  note?: string
}

export type Tone = 'good' | 'caution' | 'bad' | 'neutral'

export interface NormalizedGrounding {
  status: GroundingStatus | 'unknown'
  mode: string | null
  findings: GroundingFinding[]
  citedSources: number[]
  invalidCitations: number[]
  abstained: boolean
  latencyMs: number | null
}

export const GROUNDING_DISCLAIMER =
  'These checks only look for names, numbers, dates and citations in the retrieved text. ' +
  'They do not verify that an answer is true or that the text supports its meaning.'

const MAX_FINDINGS = 50
const STATUSES: readonly string[] = ['not_checked', 'supported', 'warning', 'rejected']
const SEVERITIES: readonly string[] = ['info', 'warning', 'failure']

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v)

function indexList(v: unknown): number[] {
  if (!Array.isArray(v)) return []
  const seen = new Set<number>()
  for (const item of v) {
    if (typeof item === 'number' && Number.isInteger(item) && item >= 0) seen.add(item)
  }
  return [...seen].sort((a, b) => a - b)
}

/** Turn whatever the API (or localStorage) gave us into a safe structure, or null if there is none. */
export function normalizeGrounding(raw: unknown): NormalizedGrounding | null {
  if (!isRecord(raw)) return null
  const findings: GroundingFinding[] = []
  if (Array.isArray(raw.findings)) {
    for (const f of raw.findings) {
      if (!isRecord(f) || typeof f.code !== 'string' || !f.code) continue
      findings.push({
        code: f.code,
        severity: SEVERITIES.includes(f.severity as string) ? (f.severity as FindingSeverity) : 'info',
        term: typeof f.term === 'string' && f.term ? f.term : null,
        detail: typeof f.detail === 'string' ? f.detail : '',
      })
      if (findings.length >= MAX_FINDINGS) break
    }
  }
  return {
    status: STATUSES.includes(raw.status as string) ? (raw.status as GroundingStatus) : 'unknown',
    mode: typeof raw.mode === 'string' && raw.mode ? raw.mode : null,
    findings,
    citedSources: indexList(raw.cited_sources),
    invalidCitations: indexList(raw.invalid_citations),
    abstained: raw.abstained === true,
    latencyMs: typeof raw.latency_ms === 'number' && Number.isFinite(raw.latency_ms) ? raw.latency_ms : null,
  }
}

export interface StatusPresentation {
  label: string
  tone: Tone
  summary: string
}

export function statusPresentation(status: NormalizedGrounding['status']): StatusPresentation {
  switch (status) {
    case 'supported':
      return { label: 'Terms found in sources', tone: 'good',
        summary: 'The names, numbers and dates in the answer were found in the retrieved text.' }
    case 'warning':
      return { label: 'Evidence needs review', tone: 'caution',
        summary: 'Evidence needs review. Some terms or citations could not be fully matched to the retrieved text.' }
    case 'rejected':
      return { label: 'Evidence check failed', tone: 'bad',
        summary: 'Evidence check failed. See the details for what could not be matched to the retrieved text.' }
    case 'not_checked':
      return { label: 'Not checked', tone: 'neutral', summary: 'The answer was not checked against the retrieved text.' }
    default:
      return { label: 'Grounding result unavailable', tone: 'neutral',
        summary: 'The grounding result was not recognised, so nothing is shown about it.' }
  }
}

/** Plain explanation for a `not_checked` (or unknown) result, from the most specific cause. */
export function notCheckedReason(g: NormalizedGrounding): string {
  const codes = new Set(g.findings.map(f => f.code))
  if (g.abstained || codes.has('abstention')) {
    return 'The answer declined to answer, so there was nothing to check.'
  }
  if (codes.has('input_too_large')) return 'The question, answer or retrieved text was too large to check.'
  if (codes.has('grounding_error')) return 'The grounding check could not be completed.'
  if (codes.has('empty_answer')) return 'The answer was empty.'
  if (codes.has('no_evidence')) return 'There was no retrieved text to check against.'
  if (codes.has('premise_no_anchors')) return 'The question has no names, numbers or dates that can be checked.'
  return 'Nothing in the answer could be checked.'
}

export function modeLabel(mode: string | null): string | null {
  if (mode === 'warn') return 'Warn'
  if (mode === 'enforce') return 'Enforce (not active yet)'
  return mode ? mode : null
}

export type FindingGroup = 'question' | 'answer' | 'general'

export function findingGroup(code: string): FindingGroup {
  if (code.startsWith('premise_')) return 'question'
  if (code.startsWith('answer_') || code.startsWith('citation_') || code === 'abstention' || code === 'empty_answer') {
    return 'answer'
  }
  return 'general'
}

export interface DescribedFinding {
  code: string
  severity: FindingSeverity
  text: string
}

const quote = (term: string | null | undefined) => (term ? `"${term}"` : 'A term')

/** One readable line for a finding; unknown codes fall back to the backend's own detail text. */
export function describeFinding(f: GroundingFinding): DescribedFinding {
  let text: string
  switch (f.code) {
    case 'premise_terms_present':
      text = 'All names, numbers and dates in the question appear in the retrieved text.'
      break
    case 'premise_term_absent':
      text = `${quote(f.term)} from the question does not appear in the retrieved text.`
      break
    case 'premise_no_anchors':
      text = 'The question has no names, numbers or dates that can be checked.'
      break
    case 'answer_terms_present':
      text = 'The names, numbers and dates in the answer appear in the retrieved text.'
      break
    case 'answer_term_absent':
      text = `${quote(f.term)} in the answer does not appear in the retrieved text.`
      break
    case 'answer_term_absent_weak':
      text = `${quote(f.term)} in the answer may not appear in the retrieved text.`
      break
    case 'citation_missing':
      text = 'The answer does not cite a source.'
      break
    case 'citation_misattributed':
      text = `${quote(f.term)} is in the retrieved text, but not in the source the answer cites for it.`
      break
    case 'citation_out_of_range':
      text = `The answer cites Source ${f.term ?? '?'}, which was not provided.`
      break
    case 'abstention':
      text = 'The answer declines to answer.'
      break
    case 'empty_answer':
      text = 'The answer is empty.'
      break
    case 'no_evidence':
      text = 'There was no retrieved text to check against.'
      break
    case 'input_too_large':
      text = 'The input was too large to check.'
      break
    case 'grounding_error':
      text = 'The grounding check could not be completed.'
      break
    default:
      text = f.detail || 'Additional grounding note.'
  }
  return { code: f.code, severity: f.severity, text }
}

export interface GroupedFindings {
  question: DescribedFinding[]
  answer: DescribedFinding[]
  general: DescribedFinding[]
}

/** Findings grouped by what they are about. This is not a separate status per group. */
export function groupFindings(findings: GroundingFinding[]): GroupedFindings {
  const grouped: GroupedFindings = { question: [], answer: [], general: [] }
  for (const f of findings) grouped[findingGroup(f.code)].push(describeFinding(f))
  return grouped
}

export interface CitationChips {
  linked: number[]    // cited and present in the displayed sources: can scroll to the source card
  unlinked: number[]  // cited, valid for the backend, but no source card is displayed for it
  invalid: number[]   // out of range for the sources that were provided
}

export function citationChips(g: NormalizedGrounding, shownSources: number): CitationChips {
  const count = Number.isInteger(shownSources) && shownSources > 0 ? shownSources : 0
  const valid = g.citedSources.filter(n => n >= 1)
  return {
    linked: valid.filter(n => n <= count),
    unlinked: valid.filter(n => n > count),
    invalid: g.invalidCitations,
  }
}

export function formatLatency(ms: number | null): string | null {
  if (ms === null || ms < 0) return null
  return ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`
}
