import { useState } from 'react'
import { Activity } from 'lucide-react'
import type { RetrievalResult } from '../types'
import { STRATEGY_LABELS } from '../types'

function RetrievalInspector({ query, sources, strategy }: { query: string, sources: RetrievalResult[], strategy?: string | null }) {
  const [expanded, setExpanded] = useState(false)

  if (!sources || sources.length === 0) return null

  return (
    <div className="mt-5 mb-1">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-2 text-[12px] font-medium text-gray-500 hover:text-gray-300 transition-colors"
      >
        <Activity className="w-3.5 h-3.5" />
        Retrieval details
      </button>

      {expanded && (
        <div className="mt-3 bg-[#1c1c1c] border border-white/5 rounded-xl p-5 text-[13px] text-gray-400">
           <div className="mb-4 pb-4 border-b border-white/5">
             <div className="text-gray-500 mb-1">Query</div>
             <div className="text-gray-200">"{query}"</div>
             {strategy && (
               <div className="mt-3">
                 <span className="text-gray-500 mr-2">Strategy</span>
                 <span className="text-gray-200">{STRATEGY_LABELS[strategy] ?? strategy}</span>
                 {(strategy === 'hybrid' || strategy === 'hybrid_rerank') && (
                   <div className="mt-1 text-[12px] text-gray-500">Dense and BM25 rankings fused with Reciprocal Rank Fusion: score = sum of 1 / (k + rank), k = 60 by default.</div>
                 )}
                 {strategy === 'hybrid_rerank' && (
                   <div className="mt-1 text-[12px] text-gray-500">The top fused candidates were then reordered by a cross-encoder that reads the question and each chunk together.</div>
                 )}
               </div>
             )}
             <div className="mt-3 text-emerald-500/80 font-medium">{sources.length} selected chunk{sources.length === 1 ? '' : 's'}</div>
           </div>

           <div className="flex flex-col gap-6">
             {sources.map((src, idx) => (
               <div key={idx} className="flex flex-col">
                  <div className="text-gray-300 font-medium mb-3">
                    {src.metadata.filename} {src.metadata.page !== null ? `· Page ${src.metadata.page}` : ''} · Chunk {src.metadata.chunk_index}
                  </div>
                  <div className="font-mono text-[12.5px] flex flex-col gap-1.5">
                    {src.rrf_score != null ? (
                      <>
                        <div className="flex justify-between max-w-[280px]">
                          <span>Dense rank</span>
                          <span>{src.dense_rank ?? 'not in top list'}</span>
                        </div>
                        <div className="flex justify-between max-w-[280px]">
                          <span>Semantic similarity</span>
                          <span>{src.semantic_score != null ? src.semantic_score.toFixed(3) : 'n/a'}</span>
                        </div>
                        <div className="flex justify-between max-w-[280px]">
                          <span>BM25 rank</span>
                          <span>{src.bm25_rank ?? 'not in top list'}</span>
                        </div>
                        <div className="flex justify-between max-w-[280px]">
                          <span>BM25 score</span>
                          <span>{src.bm25_score != null ? src.bm25_score.toFixed(3) : 'n/a'}</span>
                        </div>
                        <div className="flex justify-between max-w-[280px] text-gray-300">
                          <span>RRF score</span>
                          <span>{src.rrf_score.toFixed(4)}</span>
                        </div>
                        {src.rerank_score != null && (
                          <>
                            <div className="flex justify-between max-w-[280px]">
                              <span>Rank before rerank</span>
                              <span>{src.hybrid_rank ?? 'n/a'}</span>
                            </div>
                            <div className="flex justify-between max-w-[280px] text-gray-300">
                              <span>Reranker score</span>
                              <span>{src.rerank_score.toFixed(3)}</span>
                            </div>
                          </>
                        )}
                      </>
                    ) : (
                      <>
                        <div className="flex justify-between max-w-[280px]">
                          <span>Semantic similarity</span>
                          <span>{(src.semantic_score ?? src.score).toFixed(3)}</span>
                        </div>
                        <div className="flex justify-between max-w-[280px]">
                          <span>Lexical boost</span>
                          <span>+{(src.lexical_boost ?? 0).toFixed(3)}</span>
                        </div>
                        <div className="flex justify-between max-w-[280px] text-gray-300">
                          <span>Final score</span>
                          <span>{(src.final_score ?? src.score).toFixed(3)}</span>
                        </div>
                        <div className="flex justify-between max-w-[280px]">
                          <span>Threshold</span>
                          <span>0.500</span>
                        </div>
                      </>
                    )}
                    <div className="mt-1 text-emerald-500/80">
                      {src.selected !== false ? '✓ Selected' : '✗ Dropped'}
                    </div>
                  </div>
               </div>
             ))}
           </div>
        </div>
      )}
    </div>
  )
}

export default RetrievalInspector
