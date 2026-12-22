import type { GroundingInfo } from './utils/grounding'

export interface IngestionResponse {
  filename: string
  file_type: string
  total_characters: number
  total_chunks: number
  embedded_chunks: number
  collection: string
  already_indexed?: boolean
}

export interface DocumentItem {
  document_id: string
  filename: string
  file_type: string
  chunk_count: number
}

export interface ChunkMetadata {
  document_id: string
  filename: string
  file_type: string
  page: number | null
  chunk_index: number
  char_start: number
  char_end: number
}

export interface ChunkResponse {
  text: string
  metadata: ChunkMetadata
}

export interface RetrievalResult {
  text: string
  score: number
  semantic_score?: number
  lexical_boost?: number
  final_score?: number
  selected?: boolean
  // Hybrid-only diagnostics (null for dense results)
  dense_rank?: number | null
  bm25_rank?: number | null
  bm25_score?: number | null
  rrf_score?: number | null
  // hybrid_rerank-only diagnostics
  rerank_score?: number | null
  rerank_rank?: number | null
  hybrid_rank?: number | null
  metadata: {
    document_id: string
    filename: string
    file_type: string
    page: number | null
    chunk_index: number
    char_start: number
    char_end: number
  }
}

export interface ReproducibilityInfo {
  prompt: string
  model: string
  temperature: number
}

export type RetrievalStrategy = 'dense' | 'hybrid' | 'hybrid_rerank'

export const STRATEGY_OPTIONS: RetrievalStrategy[] = ['dense', 'hybrid', 'hybrid_rerank']

export const STRATEGY_LABELS: Record<string, string> = {
  dense: 'Dense search',
  hybrid: 'Hybrid search (dense + BM25)',
  hybrid_rerank: 'Hybrid + rerank (cross-encoder)',
}

export interface ChatMessage {
  role: "user" | "assistant"
  content: string
  sources?: RetrievalResult[]
  operation?: 'ask' | 'compare'
  reproducibility?: ReproducibilityInfo
  retrievalStrategy?: string | null
  retrievalNote?: string | null
  grounding?: GroundingInfo | null
}

export interface ChatSession {
  id: string
  title: string
  createdAt: number
  messages: ChatMessage[]
}

export interface RAGResponse {
  answer: string
  sources: RetrievalResult[]
  reproducibility?: ReproducibilityInfo
  retrieval_strategy?: string | null
  retrieval_note?: string | null
  retrieval_latency?: number | null
  grounding?: GroundingInfo | null
}

export interface ChunkEvalInfo {
  rank: number
  filename: string
  metadata: any
  is_relevant: boolean
}

export interface EvaluationCaseResult {
  id: string
  category: string
  question: string
  answerable: boolean
  answer: string
  expected_terms: string[]
  missing_answer_terms: string[]
  missing_source_terms: string[]
  sources_count: number
  has_sources: boolean
  answer_passed: boolean
  sources_passed: boolean
  latency: number
  diagnosis: string
  retrieval_hit?: boolean
  precision_at_k?: number
  mrr?: number
  reproducibility?: ReproducibilityInfo
  retrieved_chunks_info?: ChunkEvalInfo[]
  retrieval_strategy?: string | null
  retrieval_latency?: number | null
}

export interface EvaluationSummary {
  total_questions: number
  answerable_questions: number
  unanswerable_questions: number
  retrieval_success_count: number
  answer_term_pass_count: number
  refusal_success_count: number
  average_latency: number
  avg_precision_at_k: number
  avg_mrr: number
  retrieval_hit_rate: number
  retrieval_strategy?: string | null
  average_retrieval_latency?: number | null
}

export interface EvaluationResponse {
  summary: EvaluationSummary
  results: EvaluationCaseResult[]
}
