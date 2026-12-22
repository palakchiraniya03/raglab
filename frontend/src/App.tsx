import { useState, useEffect, useRef } from 'react'
import { Database, FileText, CheckCircle, AlertCircle, Loader2, Plus, ArrowUp, MessageSquare, BarChart2, Trash2 } from 'lucide-react'
import GroundingBadge from './components/GroundingBadge'
import type { IngestionResponse, DocumentItem, ChunkResponse, RetrievalStrategy, ChatSession, RAGResponse } from './types'
import { STRATEGY_OPTIONS, STRATEGY_LABELS } from './types'
import { API_BASE } from './config'
import SourceCard from './components/SourceCard'
import RetrievalInspector from './components/RetrievalInspector'
import EvaluationDashboard from './components/EvaluationDashboard'
import ReproducibilityInspector from './components/ReproducibilityInspector'
import KnowledgeBaseExplorer from './components/KnowledgeBaseExplorer'
import { scrollToSource, renderMessageContent } from './utils/messages'

function App() {
  const [backendStatus, setBackendStatus] = useState<string>('checking...')

  // Ingestion state
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const uploadInFlight = useRef(false) // blocks a second submit before React re-renders
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<IngestionResponse | null>(null)
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [documentsLoading, setDocumentsLoading] = useState(false)

  // Chat state
  const [sessions, setSessions] = useState<ChatSession[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const [activeView, setActiveView] = useState<'chat' | 'evaluation' | 'knowledge'>('chat')
  const [sessionsLoaded, setSessionsLoaded] = useState(false)

  // Knowledge Base Explorer state
  const [selectedDocumentId, setSelectedDocumentId] = useState<string | null>(null)
  const [documentChunks, setDocumentChunks] = useState<ChunkResponse[]>([])
  const [chunksLoading, setChunksLoading] = useState(false)
  const [chunksError, setChunksError] = useState<string | null>(null)

  const fetchDocumentChunks = async (documentId: string) => {
    setChunksLoading(true)
    setChunksError(null)
    try {
      const res = await fetch(`${API_BASE}/api/documents/${documentId}/chunks`)
      if (!res.ok) {
        throw new Error('Failed to fetch chunks')
      }
      const data = await res.json()
      setDocumentChunks(data)
    } catch (err: any) {
      setChunksError(err.message)
    } finally {
      setChunksLoading(false)
    }
  }

  useEffect(() => {
    if (selectedDocumentId) {
      fetchDocumentChunks(selectedDocumentId)
    } else {
      setDocumentChunks([])
    }
  }, [selectedDocumentId])

  const [question, setQuestion] = useState('')
  const [asking, setAsking] = useState(false)
  const [askError, setAskError] = useState<string | null>(null)
  const [operation, setOperation] = useState<'ask' | 'compare'>('ask')
  const [strategy, setStrategy] = useState<RetrievalStrategy>(() =>
    STRATEGY_OPTIONS.find(s => s === localStorage.getItem('raglab_retrieval_strategy')) ?? 'dense'
  )

  useEffect(() => {
    localStorage.setItem('raglab_retrieval_strategy', strategy)
  }, [strategy])

  const messagesEndRef = useRef<HTMLDivElement>(null)

  const fetchDocuments = async () => {
    setDocumentsLoading(true)
    try {
      const res = await fetch(`${API_BASE}/api/documents`)
      if (res.ok) {
        const data = await res.json()
        setDocuments(data)
      }
    } catch (err) {
      console.error("Failed to fetch documents", err)
    } finally {
      setDocumentsLoading(false)
    }
  }

  useEffect(() => {
    if (backendStatus === 'connected') {
      fetchDocuments()
    }
  }, [backendStatus])

  // Load backend status
  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then(res => res.json())
      .then(data => {
        if (data.status === 'ok') {
          setBackendStatus('connected')
        } else {
          setBackendStatus('error')
        }
      })
      .catch(() => {
        setBackendStatus('disconnected')
      })
  }, [])

  // Load chat sessions from localStorage
  useEffect(() => {
    try {
      const saved = localStorage.getItem('raglab_chat_sessions')
      if (saved) {
        const parsed = JSON.parse(saved)
        if (Array.isArray(parsed)) {
          setSessions(parsed)
          if (parsed.length > 0) {
            setActiveSessionId(parsed[0].id)
          }
        }
      }
    } catch (err) {
      console.error("Failed to load sessions", err)
    } finally {
      setSessionsLoaded(true)
    }
  }, [])

  // Save chat sessions to localStorage whenever they change
  useEffect(() => {
    if (sessionsLoaded) {
      localStorage.setItem('raglab_chat_sessions', JSON.stringify(sessions))
    }
  }, [sessions, sessionsLoaded])

  // Auto scroll to bottom
  const activeSession = sessions.find(s => s.id === activeSessionId)
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [activeSession?.messages])

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files && e.target.files.length > 0 ? e.target.files[0] : null
    if (selected) {
      setFile(selected)
      setError(null)
      setResult(null)
    }
    // Clear the input so choosing the same file again still fires onChange
    // (browsers do not fire it when the selection is unchanged).
    e.target.value = ''
  }

  const handleUpload = async () => {
    if (!file || uploadInFlight.current) return
    uploadInFlight.current = true

    setUploading(true)
    setError(null)
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      let res: Response
      try {
        res = await fetch(`${API_BASE}/api/documents/ingest`, {
          method: 'POST',
          body: formData,
        })
      } catch (err) {
        console.error('Upload request failed', err)
        setError(`Could not reach the RAGLab backend at ${API_BASE}. Make sure it is running, then try again.`)
        return
      }

      if (!res.ok) {
        const errData = await res.json().catch(() => null)
        const detail = typeof errData?.detail === 'string'
          ? errData.detail
          : Array.isArray(errData?.detail)
            ? errData.detail.map((d: { msg?: string }) => d?.msg).filter(Boolean).join('; ')
            : ''
        console.error('Upload rejected by the backend', res.status, errData)
        setError(
          detail ||
            (res.status >= 500
              ? `The backend failed while indexing the file (HTTP ${res.status}). Check the backend terminal for details.`
              : `The upload was rejected (HTTP ${res.status}).`)
        )
        return
      }

      const data: IngestionResponse = await res.json()
      setResult(data)
      setFile(null)
      fetchDocuments()
    } catch (err) {
      console.error('Unexpected upload error', err)
      setError(`Unexpected error while uploading: ${err instanceof Error ? err.message : String(err)}`)
    } finally {
      uploadInFlight.current = false
      setUploading(false)
    }
  }

  const [deletingDocs, setDeletingDocs] = useState<string[]>([])

  const handleDeleteDocument = async (docId: string, filename: string) => {
    if (!window.confirm(`Are you sure you want to delete "${filename}" from the Knowledge Base?`)) return;

    setDeletingDocs(prev => [...prev, docId]);
    try {
      const res = await fetch(`${API_BASE}/api/documents/${docId}`, {
        method: 'DELETE'
      });
      if (res.ok) {
        fetchDocuments(); // Refresh list
      } else {
        const errData = await res.json().catch(() => null);
        setError(errData?.detail || "Failed to delete document");
      }
    } catch (err) {
      setError("Network error deleting document");
    } finally {
      setDeletingDocs(prev => prev.filter(id => id !== docId));
    }
  }

  const generateTitle = (q: string) => q.length > 40 ? q.substring(0, 40) + '...' : q

  const handleAsk = async () => {
    if (!question.trim()) return

    setAsking(true)
    setAskError(null)

    const currentQuery = question.trim()
    setQuestion('')

    let targetSessionId = activeSessionId
    if (!targetSessionId) {
      targetSessionId = Date.now().toString()
      setActiveSessionId(targetSessionId)
    }
    const finalSessionId = targetSessionId

    setSessions(prev => {
      const idx = prev.findIndex(s => s.id === finalSessionId)
      if (idx === -1) {
        const newSession: ChatSession = {
          id: finalSessionId,
          title: generateTitle(currentQuery),
          createdAt: Date.now(),
          messages: [{ role: "user", content: currentQuery, operation }]
        }
        return [newSession, ...prev]
      } else {
        const newSessions = [...prev]
        const updatedSession = { ...newSessions[idx] }
        if (updatedSession.messages.length === 0) {
          updatedSession.title = generateTitle(currentQuery)
        }
        updatedSession.messages = [...updatedSession.messages, { role: "user", content: currentQuery, operation }]
        newSessions[idx] = updatedSession
        return newSessions
      }
    })

    try {
      const res = await fetch(`${API_BASE}/api/rag/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: currentQuery, top_k: 5, operation, strategy })
      })

      if (!res.ok) {
        const errData = await res.json().catch(() => null)
        throw new Error(errData?.detail || `Request failed with status ${res.status}`)
      }

      const data: RAGResponse = await res.json()

      setSessions(prev => {
        const newSessions = [...prev]
        const idx = newSessions.findIndex(s => s.id === finalSessionId)
        if (idx !== -1) {
          const updatedSession = { ...newSessions[idx] }
          updatedSession.messages = [
            ...updatedSession.messages,
            {
              role: "assistant",
              content: data.answer,
              sources: data.sources,
              reproducibility: data.reproducibility,
              retrievalStrategy: data.retrieval_strategy,
              retrievalNote: data.retrieval_note,
              grounding: data.grounding ?? null,
            }
          ]
          newSessions[idx] = updatedSession
        }
        return newSessions
      })
    } catch (err: any) {
      setAskError(err.message || 'An unexpected error occurred.')
    } finally {
      setAsking(false)
    }
  }

  const hasMessages = activeSession && activeSession.messages.length > 0

  return (
    <div className="flex h-screen bg-[#212121] text-gray-100 font-sans overflow-hidden selection:bg-white/20">

      {/* DESKTOP SIDEBAR */}
      <aside className="w-[260px] bg-[#171717] flex-col shrink-0 md:flex hidden relative">
        <div className="p-4 flex flex-col h-full">

           {/* Logo / Header */}
           <div className="flex items-center gap-3 mb-6 px-2">
             <div className="w-8 h-8 rounded-full bg-white flex items-center justify-center shrink-0">
               <Database className="w-5 h-5 text-black" />
             </div>
             <div className="flex flex-col">
               <span className="font-semibold text-[15px] text-gray-100 tracking-tight">RAGLab</span>
               <span className="text-xs text-gray-400">Offline RAG Workbench</span>
             </div>
           </div>

           {/* Navigation */}
           <div className="flex flex-col gap-1 mb-6">
             <button
               onClick={() => { setActiveView('chat'); setActiveSessionId(null); }}
               className={`flex items-center gap-3 px-3 py-2.5 rounded-lg border transition-colors cursor-pointer w-full ${activeView === 'chat' ? 'bg-[#2f2f2f] border-white/10 text-gray-200' : 'border-transparent text-gray-400 hover:bg-[#212121] hover:text-gray-300'}`}
             >
                <MessageSquare className="w-4 h-4" />
                <span className="text-[14px] font-medium">Chat</span>
             </button>
             <button
               onClick={() => setActiveView('evaluation')}
               className={`flex items-center gap-3 px-3 py-2.5 rounded-lg border transition-colors cursor-pointer w-full ${activeView === 'evaluation' ? 'bg-[#2f2f2f] border-white/10 text-gray-200' : 'border-transparent text-gray-400 hover:bg-[#212121] hover:text-gray-300'}`}
             >
                <BarChart2 className="w-4 h-4" />
                <span className="text-[14px] font-medium">Evaluation</span>
             </button>
             <button
               onClick={() => setActiveView('knowledge')}
               className={`flex items-center gap-3 px-3 py-2.5 rounded-lg border transition-colors cursor-pointer w-full ${activeView === 'knowledge' ? 'bg-[#2f2f2f] border-white/10 text-gray-200' : 'border-transparent text-gray-400 hover:bg-[#212121] hover:text-gray-300'}`}
             >
                <Database className="w-4 h-4" />
                <span className="text-[14px] font-medium">Knowledge Base</span>
             </button>
           </div>

           {/* Chats List */}
           <div className="flex-1 overflow-y-auto min-h-0 mb-4">
             <div className="px-2 mb-2 text-xs font-semibold text-gray-500 uppercase tracking-wider">Recent</div>
             {sessions.length === 0 ? (
               <div className="px-3 text-[13px] text-gray-500">No conversations yet</div>
             ) : (
               <div className="flex flex-col gap-1">
                 {sessions.map(s => (
                   <button
                     key={s.id}
                     onClick={() => { setActiveSessionId(s.id); setActiveView('chat'); }}
                     className={`flex items-center w-full px-3 py-2 rounded-lg text-left text-[13px] transition-colors ${activeSessionId === s.id ? 'bg-[#2f2f2f] text-gray-200' : 'text-gray-400 hover:bg-[#212121]'}`}
                   >
                     <MessageSquare className={`w-3.5 h-3.5 mr-2 shrink-0 ${activeSessionId === s.id ? 'text-gray-300' : 'text-gray-500'}`} />
                     <span className="truncate">{s.title}</span>
                   </button>
                 ))}
               </div>
             )}
           </div>

           {/* Knowledge Base */}
           <div className="shrink-0 border-t border-white/5 pt-4 mb-2">
             <div className="px-2 mb-3 text-xs font-semibold text-gray-500 uppercase tracking-wider flex justify-between items-center">
                Knowledge Base
                <label className="cursor-pointer text-gray-400 hover:text-gray-200 transition-colors" title="Add document">
                   <Plus className="w-3.5 h-3.5" />
                   <input type="file" className="hidden" accept=".pdf,.txt,.md,.docx" onChange={handleFileChange} />
                </label>
             </div>

             {/* Uploading Status */}
             {file && !uploading && !result && (
                <div className="px-3 py-3 rounded-lg bg-[#212121] border border-white/10 mb-2 flex flex-col gap-3">
                   <div className="flex items-center gap-2 overflow-hidden">
                      <FileText className="w-4 h-4 text-gray-400 shrink-0" />
                      <span className="text-[13px] text-gray-200 truncate">{file.name}</span>
                   </div>
                   <button
                      onClick={handleUpload}
                      className="w-full py-1.5 bg-white text-black text-[13px] font-medium rounded hover:bg-gray-200 transition-colors"
                    >
                      Upload & Index
                    </button>
                </div>
             )}

             {uploading && (
               <div className="px-3 py-3 rounded-lg bg-[#212121] border border-white/10 mb-2 flex items-center gap-3">
                  <Loader2 className="w-4 h-4 animate-spin text-gray-400" />
                  <span className="text-[13px] text-gray-300">Indexing...</span>
               </div>
             )}

             {result && !uploading && (
               <div
                 role="status"
                 className={`px-3 py-3 rounded-lg border mb-2 flex items-start gap-2 ${result.already_indexed ? 'bg-amber-900/20 border-amber-900/30' : 'bg-emerald-900/20 border-emerald-900/30'}`}
               >
                  <CheckCircle className={`w-4 h-4 shrink-0 mt-0.5 ${result.already_indexed ? 'text-amber-500' : 'text-emerald-500'}`} />
                  <span className={`text-[13px] leading-tight break-words min-w-0 ${result.already_indexed ? 'text-amber-400' : 'text-emerald-400'}`}>
                    {result.already_indexed
                      ? `Already indexed: ${result.filename}`
                      : `Indexed ${result.filename} (${result.total_chunks} ${result.total_chunks === 1 ? 'chunk' : 'chunks'})`}
                  </span>
               </div>
             )}

             {error && (
               <div className="px-3 py-3 rounded-lg bg-red-900/20 border border-red-900/30 mb-2 flex items-start gap-2">
                  <AlertCircle className="w-4 h-4 text-red-500 shrink-0 mt-0.5" />
                  <span className="text-[13px] text-red-400 leading-tight">{error}</span>
               </div>
             )}

             {documentsLoading && documents.length === 0 ? (
               <div className="px-3 py-2 flex items-center gap-2 text-[13px] text-gray-500">
                  <Loader2 className="w-3.5 h-3.5 animate-spin" /> Loading...
               </div>
             ) : documents.length > 0 ? (
               <div className="flex flex-col gap-1 overflow-y-auto max-h-[30vh]">
                 {documents.map((doc, idx) => (
                   <div key={idx} className="px-3 py-2.5 rounded-lg hover:bg-[#212121] transition-colors cursor-default group flex flex-col gap-1.5 mx-1 relative">
                      <div className="flex items-center gap-2 pr-6">
                         <FileText className="w-4 h-4 text-gray-400 shrink-0" />
                         <span className="text-[14px] text-gray-200 truncate" title={doc.filename}>{doc.filename}</span>
                      </div>
                      <div className="flex items-center gap-3 text-xs text-gray-500 pl-6">
                         <span className="uppercase">{doc.file_type}</span>
                         <span className="flex items-center gap-1"><CheckCircle className="w-3 h-3 text-emerald-500/80"/> {doc.chunk_count} chunks</span>
                      </div>
                      <button
                        onClick={() => handleDeleteDocument(doc.document_id, doc.filename)}
                        disabled={deletingDocs.includes(doc.document_id)}
                        className="absolute right-3 top-2.5 text-gray-500 hover:text-red-400 opacity-0 group-hover:opacity-100 transition-all disabled:opacity-100 p-1 cursor-pointer"
                        title="Delete document"
                      >
                        {deletingDocs.includes(doc.document_id) ? (
                           <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                           <Trash2 className="w-3.5 h-3.5" />
                        )}
                      </button>
                   </div>
                 ))}
               </div>
             ) : (!file && !uploading && (
               <div className="px-3 text-[13px] text-gray-500">No documents indexed</div>
             ))}
           </div>

           {/* Footer: Status */}
           <div className="pt-4 border-t border-white/5 flex items-center gap-2 px-2 text-[13px]">
             {backendStatus === 'connected' ? (
                <div className="flex items-center gap-2 text-gray-400">
                  <div className="w-2 h-2 bg-emerald-500 rounded-full"></div>
                  Backend connected
                </div>
              ) : backendStatus === 'checking...' ? (
                <div className="flex items-center gap-2 text-gray-500">
                  <div className="w-2 h-2 bg-yellow-500 rounded-full"></div>
                  Checking status
                </div>
              ) : (
                <div className="flex items-center gap-2 text-gray-500">
                  <div className="w-2 h-2 bg-red-500 rounded-full"></div>
                  Backend offline
                </div>
              )}
           </div>
        </div>
      </aside>

      {/* MOBILE HEADER */}
      <div className="md:hidden flex items-center justify-between p-4 bg-[#212121] absolute top-0 w-full z-10 border-b border-white/5">
         <div className="font-semibold text-gray-200">RAGLab</div>
         <button onClick={() => setActiveSessionId(null)} className="text-gray-300">
           <Plus className="w-5 h-5" />
         </button>
      </div>

      {/* MAIN WORKSPACE */}
      <main className="flex-1 flex flex-col min-w-0 bg-[#212121] relative h-full">
        {activeView === 'evaluation' ? (
          <EvaluationDashboard />
        ) : activeView === 'knowledge' ? (
          <KnowledgeBaseExplorer
            documents={documents}
            documentsLoading={documentsLoading}
            selectedDocumentId={selectedDocumentId}
            setSelectedDocumentId={setSelectedDocumentId}
            documentChunks={documentChunks}
            chunksLoading={chunksLoading}
            chunksError={chunksError}
          />
        ) : (
          <>
             <div className="flex-1 overflow-y-auto">
                <div className="max-w-3xl mx-auto pt-20 md:pt-10 pb-40 px-4 md:px-6">

                   {/* Empty State */}
                   {!hasMessages && !asking && (
                     <div className="flex flex-col items-center justify-center h-[60vh] text-center">
                        <div className="w-12 h-12 bg-white flex items-center justify-center rounded-full mb-6">
                           <Database className="w-6 h-6 text-black" />
                        </div>
                        <h2 className="text-2xl font-semibold text-gray-200 mb-2">Ask your documents</h2>
                        <p className="text-[15px] text-gray-400">Upload a document and ask questions grounded in its contents.</p>
                     </div>
                   )}

                   {/* Active Conversation */}
                   {hasMessages && (
                     <div className="flex flex-col gap-8 animate-in fade-in duration-500">
                        {activeSession!.messages.map((msg, msgIdx) => {
                           if (msg.role === 'user') {
                              return (
                                <div key={msgIdx} className="flex justify-end mt-4">
                                   <div className="bg-[#2f2f2f] px-5 py-3.5 rounded-3xl max-w-[85%] text-[15px] text-gray-100 whitespace-pre-wrap">
                                      {msg.content}
                                      {msg.operation === 'compare' && (
                                         <span className="inline-block text-[10px] bg-[#404040] text-gray-300 px-2 py-0.5 rounded-full ml-2 uppercase tracking-wide align-middle">Compare</span>
                                      )}
                                   </div>
                                </div>
                              )
                           } else {
                              return (
                                <div key={msgIdx} className="flex gap-4">
                                   <div className="w-8 h-8 rounded-full bg-white flex flex-shrink-0 items-center justify-center mt-1">
                                      <Database className="w-5 h-5 text-black" />
                                   </div>
                                   <div className="flex flex-col min-w-0 w-full">

                                      {/* Answer Text */}
                                      <div className="text-[16px] text-gray-200 leading-relaxed whitespace-pre-wrap">
                                         {renderMessageContent(msg.content, msgIdx)}
                                      </div>

                                      {/* Grounding: term-presence checks only (renders nothing without data) */}
                                      <GroundingBadge
                                         grounding={msg.grounding}
                                         sourceCount={msg.sources?.length ?? 0}
                                         onSourceClick={(n) => scrollToSource(msgIdx, n)}
                                      />

                                      {/* Retrieval strategy used (older saved messages have none) */}
                                      {msg.retrievalStrategy && (
                                         <div className="mt-3 text-[11px] uppercase tracking-wider text-gray-500">
                                            Retrieved with {STRATEGY_LABELS[msg.retrievalStrategy] ?? msg.retrievalStrategy}
                                         </div>
                                      )}
                                      {msg.retrievalNote && (
                                         <div className="mt-1 text-[12px] text-amber-400/80">{msg.retrievalNote}</div>
                                      )}

                                      {/* Retrieval Inspector */}
                                      {msg.sources && msg.sources.length > 0 && (
                                         <RetrievalInspector query={activeSession!.messages[msgIdx - 1]?.content || ''} sources={msg.sources} strategy={msg.retrievalStrategy} />
                                      )}

                                      {/* Reproducibility Inspector */}
                                      {msg.reproducibility && (
                                         <ReproducibilityInspector info={msg.reproducibility} />
                                      )}
                                      {/* Sources Block */}
                                      {msg.sources && msg.sources.length > 0 && (
                                        <div className="mt-6 border-t border-white/5 pt-5">
                                          <div className="text-[12px] font-semibold text-gray-500 uppercase tracking-wider mb-4">
                                            Sources
                                          </div>
                                          <div className="flex flex-col gap-3">
                                            {msg.sources.map((source, idx) => (
                                              <SourceCard
                                                key={idx}
                                                source={source}
                                                query={activeSession!.messages[msgIdx - 1]?.content || ''}
                                                index={idx + 1}
                                                id={`source-${msgIdx}-${idx + 1}`}
                                              />
                                            ))}
                                          </div>
                                        </div>
                                      )}
                                   </div>
                                </div>
                              )
                           }
                        })}
                        {asking && (
                           <div className="flex gap-4">
                              <div className="w-8 h-8 rounded-full bg-white flex flex-shrink-0 items-center justify-center mt-1">
                                 <Database className="w-5 h-5 text-black" />
                              </div>
                              <div className="flex items-center text-gray-400">
                                 <Loader2 className="w-5 h-5 animate-spin" />
                              </div>
                           </div>
                        )}
                        <div ref={messagesEndRef} />
                     </div>
                   )}
                </div>
             </div>

             {/* COMPOSER AT BOTTOM */}
             <div className="absolute bottom-0 left-0 w-full bg-gradient-to-t from-[#212121] via-[#212121] to-transparent pt-10 pb-6 px-4 md:px-6">
                <div className="max-w-3xl mx-auto relative">

                   {askError && (
                     <div className="mb-3 px-4 py-3 bg-red-900/20 border border-red-900/30 rounded-lg text-[13px] text-red-400 flex items-center gap-2">
                        <AlertCircle className="w-4 h-4 shrink-0" />
                        <span>{askError}</span>
                     </div>
                   )}

                   <div className="flex flex-wrap justify-between items-center gap-2 mb-3">
                     <div className="flex gap-2">
                       <button
                         onClick={() => setOperation('ask')}
                         className={`px-3 py-1.5 rounded-full text-[12px] font-medium transition-colors ${operation === 'ask' ? 'bg-[#404040] text-white' : 'text-gray-400 hover:text-gray-200 hover:bg-[#303030]'}`}
                       >
                          Ask
                       </button>
                       <button
                         onClick={() => setOperation('compare')}
                         className={`px-3 py-1.5 rounded-full text-[12px] font-medium transition-colors ${operation === 'compare' ? 'bg-[#404040] text-white' : 'text-gray-400 hover:text-gray-200 hover:bg-[#303030]'}`}
                       >
                          Compare
                       </button>
                     </div>
                     <div className="flex gap-2" role="group" aria-label="Retrieval strategy">
                       <button
                         onClick={() => setStrategy('dense')}
                         title="Semantic vector search (Qdrant)"
                         className={`px-3 py-1.5 rounded-full text-[12px] font-medium transition-colors ${strategy === 'dense' ? 'bg-[#404040] text-white' : 'text-gray-400 hover:text-gray-200 hover:bg-[#303030]'}`}
                       >
                          Dense Search
                       </button>
                       <button
                         onClick={() => setStrategy('hybrid')}
                         title="Dense + BM25 keyword search, fused with Reciprocal Rank Fusion"
                         className={`px-3 py-1.5 rounded-full text-[12px] font-medium transition-colors ${strategy === 'hybrid' ? 'bg-[#404040] text-white' : 'text-gray-400 hover:text-gray-200 hover:bg-[#303030]'}`}
                       >
                          Hybrid Search
                       </button>
                       <button
                         onClick={() => setStrategy('hybrid_rerank')}
                         title="Hybrid search, then a cross-encoder reorders the top candidates (more accurate ranking, about 1 second slower on CPU)"
                         className={`px-3 py-1.5 rounded-full text-[12px] font-medium transition-colors ${strategy === 'hybrid_rerank' ? 'bg-[#404040] text-white' : 'text-gray-400 hover:text-gray-200 hover:bg-[#303030]'}`}
                       >
                          Hybrid + Rerank
                       </button>
                     </div>
                   </div>

                   <div className="relative flex items-end bg-[#2f2f2f] rounded-[24px] focus-within:ring-1 ring-gray-400 shadow-md">
                      <input
                        type="text"
                        placeholder={documents.length > 0 ? "Ask something about your documents..." : "Upload a document to ask questions..."}
                        className="w-full bg-transparent text-[15px] text-gray-100 placeholder-gray-400 px-5 py-4 pr-14 focus:outline-none rounded-[24px]"
                        value={question}
                        disabled={documents.length === 0 || asking}
                        onChange={(e) => setQuestion(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault()
                            handleAsk()
                          }
                        }}
                      />
                      <div className="absolute right-2.5 bottom-2.5">
                         <button
                           onClick={handleAsk}
                           disabled={asking || !question.trim() || documents.length === 0}
                           className="w-9 h-9 rounded-full bg-white text-black hover:bg-gray-200 disabled:bg-[#404040] disabled:text-gray-500 transition-colors flex items-center justify-center"
                         >
                           {asking ? <Loader2 className="w-4 h-4 animate-spin" /> : <ArrowUp className="w-4 h-4" />}
                         </button>
                      </div>
                   </div>
                   <div className="text-center mt-3 text-[11px] text-gray-500">
                      RAGLab can make mistakes. Verify important information with the sources.
                   </div>
                </div>
             </div>
          </>
        )}
      </main>
    </div>
  )
}

export default App
