// Base URL of the RAGLab backend. Override at build time with VITE_API_BASE (for example in frontend/.env.local).
export const API_BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) ?? 'http://localhost:8000'
