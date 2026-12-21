import { useState } from 'react'
import { CheckCircle, AlertCircle, Info } from 'lucide-react'
import {
  GROUNDING_DISCLAIMER, citationChips, formatLatency, groupFindings, modeLabel, normalizeGrounding,
  notCheckedReason, statusPresentation,
} from '../utils/grounding'
import type { DescribedFinding, Tone } from '../utils/grounding'

const TONE_PILL: Record<Tone, string> = {
  good: 'bg-emerald-500/10 text-emerald-400/90 border-emerald-500/20',
  caution: 'bg-amber-500/10 text-amber-400/90 border-amber-500/20',
  bad: 'bg-red-500/10 text-red-400/90 border-red-500/20',
  neutral: 'bg-white/5 text-gray-400 border-white/10',
}

const SEVERITY_TEXT: Record<DescribedFinding['severity'], string> = {
  info: 'text-gray-400',
  warning: 'text-amber-400/90',
  failure: 'text-red-400/90',
}

function ToneIcon({ tone }: { tone: Tone }) {
  if (tone === 'good') return <CheckCircle className="w-3.5 h-3.5" aria-hidden="true" />
  if (tone === 'neutral') return <Info className="w-3.5 h-3.5" aria-hidden="true" />
  return <AlertCircle className="w-3.5 h-3.5" aria-hidden="true" />
}

function FindingList({ title, items }: { title: string, items: DescribedFinding[] }) {
  if (items.length === 0) return null
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-gray-500 mb-1.5">{title}</div>
      <ul className="flex flex-col gap-1">
        {items.map((f, i) => (
          <li key={`${f.code}-${i}`} className={`text-[12.5px] leading-snug break-words ${SEVERITY_TEXT[f.severity]}`}>
            {f.text}
          </li>
        ))}
      </ul>
    </div>
  )
}

/**
 * Compact grounding indicator for one assistant answer. It reports whether terms of the answer were
 * found in the retrieved text; it never states or implies that the answer is true. Renders nothing
 * when there is no (usable) grounding data, and never changes the answer.
 */
export default function GroundingBadge({ grounding, sourceCount, onSourceClick }: {
  grounding: unknown
  sourceCount: number
  onSourceClick: (sourceIndex: number) => void
}) {
  const [expanded, setExpanded] = useState(false)
  const g = normalizeGrounding(grounding)
  if (!g) return null

  const status = statusPresentation(g.status)
  const grouped = groupFindings(g.findings)
  const chips = citationChips(g, sourceCount)
  const mode = modeLabel(g.mode)
  const latency = formatLatency(g.latencyMs)
  const unchecked = g.status === 'not_checked' || g.status === 'unknown'
  const hasChips = chips.linked.length + chips.unlinked.length + chips.invalid.length > 0

  return (
    <div className="mt-3" data-testid="grounding-badge">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <span
          className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border text-[11px] font-medium ${TONE_PILL[status.tone]}`}
          title={status.summary}
        >
          <ToneIcon tone={status.tone} />
          {status.label}
        </span>
        <button
          onClick={() => setExpanded(!expanded)}
          aria-expanded={expanded}
          className="text-[11px] uppercase tracking-wider text-gray-500 hover:text-gray-300 font-medium transition-colors"
        >
          {expanded ? 'Hide grounding details' : 'Grounding details'}
        </button>
      </div>

      {expanded && (
        <div className="mt-3 bg-[#1e1e1e] border border-white/10 rounded-lg p-4 flex flex-col gap-3.5">
          <div className="text-[13px] text-gray-300">{status.summary}</div>
          {unchecked && <div className="text-[12.5px] text-gray-400">{notCheckedReason(g)}</div>}

          <FindingList title="Question" items={grouped.question} />
          <FindingList title="Answer" items={grouped.answer} />
          <FindingList title="Other" items={grouped.general} />

          {hasChips && (
            <div>
              <div className="text-[10px] uppercase tracking-wider text-gray-500 mb-1.5">Cited sources</div>
              <div className="flex flex-wrap items-center gap-1.5">
                {chips.linked.map(n => (
                  <button
                    key={`l-${n}`}
                    onClick={() => onSourceClick(n)}
                    title={`View Source ${n}`}
                    className="inline-flex items-center justify-center bg-[#252525] hover:bg-[#333] border border-[#444] text-[10px] text-gray-300 font-mono px-1.5 py-0.5 rounded transition-colors cursor-pointer"
                  >
                    {n}
                  </button>
                ))}
                {chips.unlinked.map(n => (
                  <span key={`u-${n}`} className="text-[10px] text-gray-500 font-mono px-1.5 py-0.5 rounded border border-white/10">
                    {n}
                  </span>
                ))}
                {chips.invalid.map(n => (
                  <span
                    key={`i-${n}`}
                    title="The answer cites a source that was not provided"
                    className="text-[10px] text-red-400/90 font-mono px-1.5 py-0.5 rounded border border-red-500/30 line-through"
                  >
                    {n}
                  </span>
                ))}
                {chips.invalid.length > 0 && (
                  <span className="text-[11px] text-red-400/90">not provided</span>
                )}
              </div>
            </div>
          )}

          <div className="text-[11px] text-gray-500 leading-snug border-t border-white/5 pt-3">
            {GROUNDING_DISCLAIMER}
          </div>
          {(mode || latency) && (
            <div className="text-[11px] text-gray-500 flex flex-wrap gap-x-4">
              {mode && <span>Mode: {mode}</span>}
              {latency && <span>Checked in {latency}</span>}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
