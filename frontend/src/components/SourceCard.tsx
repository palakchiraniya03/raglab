import { useState, useMemo } from 'react'
import { FileText } from 'lucide-react'
import type { RetrievalResult } from '../types'
import { getRelevantPassage } from '../utils/passage'

function SourceCard({ source, query, index, id }: { source: RetrievalResult, query: string, index: number, id?: string }) {
  const [expanded, setExpanded] = useState(false)
  const isLong = source.text.length > 300

  const { passage, found } = useMemo(() => {
     return getRelevantPassage(source.text, query)
  }, [source.text, query])

  return (
    <div id={id} className="bg-[#262626] border border-white/5 rounded-xl p-4 flex flex-col gap-3 transition-shadow">
       <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-gray-500 border-b border-white/5 pb-3">
          <span className="font-medium text-gray-300 flex items-center gap-1.5">
            <FileText className="w-3.5 h-3.5" />
            {index}. {source.metadata.filename}
          </span>
          {source.metadata.page !== null && <span>Page {source.metadata.page}</span>}
          <span>Chunk {source.metadata.chunk_index}</span>
          <span className="text-emerald-500/80 font-medium">
            {source.rerank_score != null ? `Rerank ${source.rerank_score.toFixed(2)}` : source.rrf_score != null ? `RRF ${source.rrf_score.toFixed(4)}` : `Score ${source.score.toFixed(3)}`}
          </span>
       </div>

       <div>
          {!expanded ? (
             <>
                <div className="text-xs font-medium text-gray-400 mb-2">
                   {found ? "Relevant passage" : "Retrieved passage"}
                </div>
                <div className="text-gray-300 text-[13.5px] leading-[1.7] whitespace-pre-wrap break-words">
                   {passage}
                </div>
             </>
          ) : (
             <>
                <div className="text-xs font-medium text-gray-400 mb-2">
                   Full chunk context
                </div>
                <div className="text-gray-400 text-[13.5px] leading-[1.7] whitespace-pre-wrap break-words">
                   {source.text}
                </div>
             </>
          )}
       </div>

       {isLong && (
          <button
             onClick={() => setExpanded(!expanded)}
             className="text-xs font-medium text-gray-500 hover:text-gray-300 transition-colors self-start mt-1"
          >
             {expanded ? "Show less" : "Show surrounding context"}
          </button>
       )}
    </div>
  )
}

export default SourceCard
