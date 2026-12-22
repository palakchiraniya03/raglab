import { useState, Fragment } from 'react'
import { CheckCircle, AlertCircle, Loader2, Activity } from 'lucide-react'
import type { RetrievalStrategy, EvaluationResponse } from '../types'
import { STRATEGY_OPTIONS, STRATEGY_LABELS } from '../types'
import { API_BASE } from '../config'

function EvaluationDashboard() {
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [data, setData] = useState<EvaluationResponse | null>(null)
  const [expandedId, setExpandedId] = useState<string | null>(null)
  const [evalStrategy, setEvalStrategy] = useState<RetrievalStrategy>('dense')

  const runEvaluation = async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API_BASE}/api/evaluation/run?strategy=${evalStrategy}`, { method: 'POST' })
      if (!res.ok) {
        let errorDetail = `Status ${res.status}: ${res.statusText || 'Evaluation request failed'}`
        try {
          const rawText = await res.text()
          if (rawText) {
            try {
              const errData = JSON.parse(rawText)
              if (errData?.detail) {
                errorDetail = `${errData.detail} (HTTP ${res.status})`
              } else {
                errorDetail = `${rawText} (HTTP ${res.status})`
              }
            } catch {
              errorDetail = `${rawText} (HTTP ${res.status})`
            }
          }
        } catch {
          // If reading response body fails, keep fallback errorDetail
        }
        throw new Error(errorDetail)
      }
      const json = await res.json()
      setData(json)
    } catch (err: any) {
      setError(err.message || 'Unknown error occurred')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="flex-1 overflow-y-auto w-full h-full p-4 md:p-8">
      <div className="max-w-5xl mx-auto flex flex-col gap-6 pt-12 md:pt-0">
        <div className="flex justify-between items-center">
          <div>
            <h1 className="text-2xl font-semibold text-gray-200">Evaluation Dashboard</h1>
            <p className="text-[14px] text-gray-400 mt-1">Run and view RAG performance metrics</p>
          </div>
          <div className="flex items-center gap-3">
            <div className="flex gap-1 bg-[#262626] border border-white/5 rounded-lg p-1">
              {STRATEGY_OPTIONS.map(s => (
                <button
                  key={s}
                  onClick={() => setEvalStrategy(s)}
                  disabled={loading}
                  className={`px-3 py-1 rounded-md text-[12px] font-medium transition-colors disabled:cursor-not-allowed ${evalStrategy === s ? 'bg-[#404040] text-white' : 'text-gray-400 hover:text-gray-200'}`}
                >
                  {s === 'dense' ? 'Dense' : s === 'hybrid' ? 'Hybrid' : 'Hybrid + Rerank'}
                </button>
              ))}
            </div>
            <button
              onClick={runEvaluation}
              disabled={loading}
              className="flex items-center gap-2 bg-white text-black px-4 py-2 rounded-lg text-sm font-medium hover:bg-gray-200 disabled:bg-[#404040] disabled:text-gray-500 disabled:cursor-not-allowed transition-colors"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Activity className="w-4 h-4" />}
              Run Evaluation
            </button>
          </div>
        </div>

        {loading && (
          <div className="p-4 bg-blue-900/20 border border-blue-900/30 rounded-xl text-blue-300 text-sm flex items-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin shrink-0 text-blue-400" />
            <span>Evaluation is running across 10 questions using {STRATEGY_LABELS[evalStrategy]}. Check your backend console logs to see which question is currently processing.</span>
          </div>
        )}

        {data?.summary.retrieval_strategy && (
          <div className="text-[13px] text-gray-400">
            Results for <span className="text-gray-200 font-medium">{STRATEGY_LABELS[data.summary.retrieval_strategy] ?? data.summary.retrieval_strategy}</span>
          </div>
        )}

        {error && (
          <div className="p-4 bg-red-900/20 border border-red-900/30 rounded-xl text-red-400 text-sm flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            {error}
          </div>
        )}

        {data && (
          <div className="flex flex-col gap-6 animate-in fade-in duration-500">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Retrieval Success</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {data.summary.retrieval_success_count}/{data.summary.answerable_questions}
                </div>
              </div>
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Answer Success</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {data.summary.answer_term_pass_count}/{data.summary.answerable_questions}
                </div>
              </div>
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Refusal Success</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {data.summary.refusal_success_count}/{data.summary.unanswerable_questions}
                </div>
              </div>
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Avg End-to-End Latency</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {data.summary.average_latency.toFixed(2)}s
                </div>
              </div>
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Avg Retrieval Latency</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {data.summary.average_retrieval_latency != null ? `${(data.summary.average_retrieval_latency * 1000).toFixed(0)}ms` : 'N/A'}
                </div>
              </div>
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Retrieval Hit Rate</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {((data.summary.retrieval_hit_rate || 0) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Avg Precision@K</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {((data.summary.avg_precision_at_k || 0) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="bg-[#262626] border border-white/5 rounded-xl p-4">
                <div className="text-gray-500 text-xs font-medium uppercase tracking-wider mb-2">Avg MRR</div>
                <div className="text-2xl font-semibold text-gray-200">
                  {((data.summary.avg_mrr || 0) * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="bg-[#262626] border border-white/5 rounded-xl overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[13px] text-gray-400">
                  <thead className="bg-[#1c1c1c] border-b border-white/5 uppercase text-[11px] font-semibold text-gray-500 tracking-wider">
                    <tr>
                      <th className="px-4 py-3 font-medium">ID</th>
                      <th className="px-4 py-3 font-medium">Question</th>
                      <th className="px-4 py-3 font-medium">Retrieval</th>
                      <th className="px-4 py-3 font-medium">Answer</th>
                      <th className="px-4 py-3 font-medium">Precision@K</th>
                      <th className="px-4 py-3 font-medium">MRR</th>
                      <th className="px-4 py-3 font-medium">Diagnosis</th>
                      <th className="px-4 py-3 font-medium">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {data.results.map((res) => (
                      <Fragment key={res.id}>
                        <tr
                          onClick={() => setExpandedId(expandedId === res.id ? null : res.id)}
                          className="hover:bg-white/[0.02] cursor-pointer transition-colors"
                        >
                          <td className="px-4 py-3.5 font-medium text-gray-300 whitespace-nowrap">{res.id}</td>
                          <td className="px-4 py-3.5 text-gray-300 truncate max-w-[200px]">{res.question}</td>
                          <td className="px-4 py-3.5">
                            {res.answerable ? (
                              res.sources_passed ? <CheckCircle className="w-4 h-4 text-emerald-500/80" /> : <AlertCircle className="w-4 h-4 text-red-500/80" />
                            ) : (
                              <span className="text-gray-500">N/A</span>
                            )}
                          </td>
                          <td className="px-4 py-3.5">
                            {res.answer_passed ? <CheckCircle className="w-4 h-4 text-emerald-500/80" /> : <AlertCircle className="w-4 h-4 text-red-500/80" />}
                          </td>
                          <td className="px-4 py-3.5 text-gray-300">
                            {res.precision_at_k !== undefined && res.precision_at_k !== null ? res.precision_at_k.toFixed(2) : 'N/A'}
                          </td>
                          <td className="px-4 py-3.5 text-gray-300">
                            {res.mrr !== undefined && res.mrr !== null ? res.mrr.toFixed(2) : 'N/A'}
                          </td>
                          <td className="px-4 py-3.5">
                            <span className={`px-2 py-1 rounded text-[11px] font-medium whitespace-nowrap ${res.diagnosis === 'Pass' ? 'bg-emerald-500/10 text-emerald-500/90' : 'bg-red-500/10 text-red-500/90'}`}>
                              {res.diagnosis}
                            </span>
                          </td>
                          <td className="px-4 py-3.5 whitespace-nowrap">{res.latency.toFixed(2)}s</td>
                        </tr>
                        {expandedId === res.id && (
                          <tr className="bg-black/20 border-b border-white/5">
                            <td colSpan={8} className="px-4 py-4">
                               <div className="flex flex-col gap-3 text-[13px] text-gray-300">
                                 <div><span className="text-gray-500 font-medium uppercase tracking-wider text-[11px] block mb-1">Question</span> {res.question}</div>
                                 <div><span className="text-gray-500 font-medium uppercase tracking-wider text-[11px] block mb-1">Generated Answer</span> {res.answer}</div>

                                 {res.answerable && (
                                   <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-2 bg-[#212121] p-3 rounded-lg border border-white/5">
                                      <div>
                                        <div className="text-gray-500 font-medium uppercase tracking-wider text-[11px] mb-1">Expected Terms</div>
                                        <div className="text-gray-300 font-mono text-[12px] break-words">{res.expected_terms.join(', ')}</div>
                                      </div>
                                      <div>
                                        <div className="text-gray-500 font-medium uppercase tracking-wider text-[11px] mb-1">Missing Terms</div>
                                        {res.missing_answer_terms.length === 0 && res.missing_source_terms.length === 0 ? (
                                           <div className="text-emerald-500/80 font-mono text-[12px]">None</div>
                                        ) : (
                                           <div className="flex flex-col gap-1 text-red-400 font-mono text-[12px] break-words">
                                              {res.missing_answer_terms.length > 0 && <div>Answer missing: {res.missing_answer_terms.join(', ')}</div>}
                                              {res.missing_source_terms.length > 0 && <div>Sources missing: {res.missing_source_terms.join(', ')}</div>}
                                           </div>
                                        )}
                                      </div>
                                   </div>
                                 )}

                                 <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-2">
                                   <div className="bg-[#212121] p-3 rounded-lg border border-white/5">
                                     <div className="text-gray-500 font-medium uppercase tracking-wider text-[11px] mb-2">Retrieval Metrics</div>
                                     <div className="grid grid-cols-3 gap-2">
                                       <div><span className="text-gray-500 font-medium text-[12px] mr-2">Hit:</span> {res.retrieval_hit !== undefined && res.retrieval_hit !== null ? (res.retrieval_hit ? 'Yes' : 'No') : 'N/A'}</div>
                                       <div><span className="text-gray-500 font-medium text-[12px] mr-2">P@K:</span> {res.precision_at_k !== undefined && res.precision_at_k !== null ? res.precision_at_k.toFixed(2) : 'N/A'}</div>
                                       <div><span className="text-gray-500 font-medium text-[12px] mr-2">MRR:</span> {res.mrr !== undefined && res.mrr !== null ? res.mrr.toFixed(2) : 'N/A'}</div>
                                     </div>
                                   </div>

                                   <div className="bg-[#212121] p-3 rounded-lg border border-white/5">
                                     <div className="text-gray-500 font-medium uppercase tracking-wider text-[11px] mb-2">Generation Info</div>
                                     <div className="grid grid-cols-2 gap-2">
                                       <div><span className="text-gray-500 font-medium text-[12px] mr-2">Model:</span> {res.reproducibility?.model || 'N/A'}</div>
                                       <div><span className="text-gray-500 font-medium text-[12px] mr-2">Temp:</span> {res.reproducibility?.temperature !== undefined ? res.reproducibility.temperature : 'N/A'}</div>
                                     </div>
                                   </div>
                                 </div>

                                 {res.retrieved_chunks_info && res.retrieved_chunks_info.length > 0 && (
                                   <div className="mt-2 bg-[#212121] p-3 rounded-lg border border-white/5">
                                     <div className="text-gray-500 font-medium uppercase tracking-wider text-[11px] mb-2">Retrieved Chunks</div>
                                     <div className="flex flex-col gap-2">
                                       {res.retrieved_chunks_info.map((chunk, idx) => (
                                         <div key={idx} className="flex flex-col text-[12px] pb-2 border-b border-white/5 last:border-0 last:pb-0">
                                           <div className="flex justify-between mb-1">
                                             <div className="font-medium text-gray-300">Rank {chunk.rank}: {chunk.filename}</div>
                                             <div className={chunk.is_relevant ? "text-emerald-500/90 font-medium" : "text-gray-500 font-medium"}>
                                               {chunk.is_relevant ? 'Relevant' : 'Not relevant'}
                                             </div>
                                           </div>
                                           {chunk.metadata && chunk.metadata.page !== undefined && (
                                             <div className="text-gray-500">Page: {chunk.metadata.page}</div>
                                           )}
                                         </div>
                                       ))}
                                     </div>
                                   </div>
                                 )}

                                 <div className="flex gap-6 mt-2 pt-2 border-t border-white/5">
                                   <div><span className="text-gray-500 font-medium mr-2">Retrieval:</span> {res.has_sources ? `${res.sources_count} chunk(s)` : 'Failed'}</div>
                                   <div><span className="text-gray-500 font-medium mr-2">Answer:</span> {res.answer_passed ? 'Passed' : 'Failed'}</div>
                                   {!res.answerable && <div><span className="text-gray-500 font-medium mr-2">Refusal:</span> {res.answer_passed ? 'Passed' : 'Failed'}</div>}
                                   <div><span className="text-gray-500 font-medium mr-2">Latency:</span> {res.latency.toFixed(2)}s</div>
                                   {res.retrieval_latency != null && (
                                     <div><span className="text-gray-500 font-medium mr-2">Retrieval:</span> {(res.retrieval_latency * 1000).toFixed(0)}ms</div>
                                   )}
                                 </div>
                               </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default EvaluationDashboard
