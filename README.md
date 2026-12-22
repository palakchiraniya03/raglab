# RAGLab

[![CI](https://github.com/palakchiraniya03/raglab/actions/workflows/ci.yml/badge.svg)](https://github.com/palakchiraniya03/raglab/actions/workflows/ci.yml)

**RAGLab** is an offline Retrieval-Augmented Generation (RAG) workbench for building, inspecting, and experimenting with document-based question answering using local AI models.

The goal is simple:

> **Bring your documents. Build a local knowledge base. Retrieve relevant information. Chat with your documents. Understand why the system answered the way it did.**

RAGLab runs locally on a CPU-only machine, without a cloud LLM, a paid API or a hosted vector database.

## At a glance

- **Three retrieval strategies, selectable per request:** `dense` (the default), `hybrid` (dense + BM25 fused with Reciprocal Rank Fusion) and `hybrid_rerank` (hybrid followed by an optional cross-encoder reranker).
- **Measured, not assumed:** the strategies are compared on a published 92-question retrieval benchmark. On it, the hit rate (a relevant chunk in the top 3) was 78.75% for dense, 83.75% for hybrid and 91.25% for hybrid + rerank. See [Benchmark methodology and results](#benchmark-methodology-and-results) for the method, the caveats and how to reproduce it. These are single-run results on a benchmark written by the project author, not independent validation.
- **Inspectable:** every answer shows its numbered sources, and a Retrieval Inspector shows how each chunk was ranked.
- **Graceful degradation:** if BM25 or the reranker is unavailable, RAGLab falls back to a simpler strategy and reports which one it actually used.

---

## Features

- 📄 Upload and process **PDF, TXT, Markdown, and DOCX** documents, with a 25 MB upload limit and validated chunk parameters
- ✂️ Character-based document chunking with configurable overlap
- 🧠 Local text embeddings using **Ollama + `nomic-embed-text`**
- 🔎 Semantic retrieval using **Qdrant**
- 🔤 **Hybrid retrieval**: a custom BM25 index fused with dense results by Reciprocal Rank Fusion
- 🎯 Optional **cross-encoder reranking** (FastEmbed, CPU) of the fused candidates
- 🏷️ Metadata-aware retrieval with document, page, and chunk information
- ⚡ Lexical relevance boosting alongside semantic similarity
- 🤖 Local answer generation using **Ollama + Gemma 3 1B**
- 💬 ChatGPT-style document question-answering interface with a retrieval strategy switch
- 📚 Persistent multi-document knowledge base
- 🔁 Duplicate document detection using SHA-256 document IDs, safe under concurrent uploads
- 🗑️ Document deletion and knowledge-base management
- 🔍 Retrieval Inspector for understanding which chunks were selected and how they were ranked
- 📑 Numbered source evidence with relevant source passages
- 🧪 Evaluation dashboard with retrieval, answer, refusal, and latency metrics, and a reproducible retrieval benchmark
- 🛡️ Tamper-evident hash-chained activity audit trail
- ✅ **Grounding check** on every answer: a model-free test of whether the answer's names, numbers and dates, and its `[Source N]` citations, appear in the retrieved text (it does not verify that an answer is true)
- 💾 Persistent local chat history
- 🔬 Experiments with retrieval `top_k` and document chunk size
- 📴 Fully local/offline AI pipeline after model setup

---

## Architecture

```text
                         RAGLab
                           │
              ┌────────────┴────────────┐
              │                         │
        React Frontend             FastAPI Backend
              │                         │
              │              ┌──────────┴──────────┐
              │              │                     │
              │        Document Pipeline      RAG Pipeline
              │              │                     │
              │       Parse → Chunk          Query Embedding
              │              │                     │
              │          Embeddings        ┌───────┴────────┐
              │              │             │   Retrieval    │
              │         ┌────┴────┐        │ dense / hybrid │
              │         │         │        │ / hybrid_rerank│
              │      Qdrant   BM25 index   └───────┬────────┘
              │         └────┬────┘                │
              │              └────────────────────►│
              │                              Context Builder
              │                                    │
              │                              Gemma 3 1B
              │                                    │
              └──────────── Answer + Sources ◄─────┘
```

### Document ingestion

```text
PDF / TXT / MD / DOCX
          ↓
   Validate (type, size, chunk parameters)
          ↓
      Parse text
          ↓
   Chunk text (blank chunks skipped)
          ↓
    Generate embeddings (all chunks first)
          ↓
   Store in local Qdrant (one write)  +  update the BM25 index
```

Chunks are embedded before anything is written, so a failed embedding never leaves a partly indexed document. If the final write fails, RAGLab removes what that request created, and only if it can establish that the request created it. Uploads of the same document at the same time are serialised, so one request cannot delete the other's data. Details are in [Ingestion behaviour](#ingestion-behaviour).

### Question answering

```text
User question
      ↓
Generate query embedding
      ↓
Retrieve chunks  (dense, hybrid or hybrid_rerank)
      ↓
Keep the best RAG_MAX_CONTEXT_CHUNKS (3) chunks
      ↓
Context builder
      ↓
Gemma 3 1B
      ↓
Grounding check (term presence, warn mode)
      ↓
Answer + source evidence + grounding status
```

---

## Retrieval pipeline

The strategy is chosen per request (`strategy` field) and defaults to `dense` (`RETRIEVAL_STRATEGY`). The frontend has a switch in the chat and in the evaluation dashboard.

### `dense` (default)

1. The question is embedded with the same model as the chunks.
2. Qdrant returns the `top_k` most similar chunks.
3. A small lexical boost (`LEXICAL_BOOST_WEIGHT`, 0.07) is added for chunks that contain the question's meaningful words.
4. Chunks whose final score is below `RETRIEVAL_SCORE_THRESHOLD` (0.50) are discarded; the rest are sorted by final score. If nothing is left, RAGLab answers that it found no relevant information.

### `hybrid`

1. The dense candidates above (with the threshold) and BM25 candidates are gathered, `HYBRID_CANDIDATE_POOL` (20) from each retriever. BM25 is a custom Okapi BM25 over all chunks (`BM25_K1` 1.5, `BM25_B` 0.75), persisted on disk and kept in sync with Qdrant.
2. The two rankings are merged with Reciprocal Rank Fusion (`RRF_K` 60).
3. A chunk found only by BM25 must contain at least one meaningful question term and satisfy a term-coverage rule: at least `HYBRID_MIN_TERM_COVERAGE` (0.5) of the question's meaningful words, with at least two matching words when the question has two or more, unless it matches a technical token such as `O(V+E)` or `HS256`. This stops a question with no real overlap (for example "What is the capital of Australia?") from pulling in loosely related chunks, so refusal still works.
4. The top `top_k` fused chunks are returned with their dense rank, BM25 rank, BM25 score and RRF score.

If the BM25 index is unavailable, the request is served by `dense` and the response says so (`retrieval_strategy`, `retrieval_note`).

### `hybrid_rerank` (optional)

1. The top `max(top_k, RERANK_CANDIDATES)` (at least 10) fused hybrid candidates are taken.
2. A cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2` through FastEmbed, ONNX on CPU) scores each (question, chunk) pair and the candidates are reordered by that score.
3. The reranker only **reorders**: it never adds or removes candidates. Results carry `rerank_score`, `rerank_rank` and `hybrid_rank` (the rank before reranking).

The model is loaded on the first reranked query only; dense and hybrid queries never load it. If FastEmbed is not installed or reranking fails, the request is served by `hybrid`, reported as `hybrid`, with an explanatory note, and a failed model load is not retried for `RERANK_RETRY_SECONDS` (60). See [Optional reranker installation](#optional-reranker-installation).

---

## Retrieval strategy comparison

| | `dense` | `hybrid` | `hybrid_rerank` |
|---|---|---|---|
| Signals | Embedding similarity + small lexical boost | Embedding similarity + BM25, fused with RRF | Hybrid, then a cross-encoder reads question and chunk together |
| Extra dependency | none | none (BM25 is built in) | optional `requirements-rerank.txt` (FastEmbed, about 80 MB model) |
| Added latency in the benchmark (reference CPU) | baseline | +51 ms on average vs dense | about 898 ms of reranking per query on top of hybrid, plus memory for the model |
| Default | yes | no | no |

The measured results are in the next section.

---

## Benchmark methodology and results

The retrieval benchmark lives in [`backend/evaluation/benchmark/`](backend/evaluation/benchmark/README.md). It measures retrieval only (no answer generation).

**Method in brief**

- 92 questions over four public documents (RFC 8259, RFC 7519, RFC 6902 and PEP 8): 80 answerable and 12 unanswerable. Question types: detail 45, exact_term 12, paraphrase 10, definition 8, numeric 5, unanswerable 12.
- Every answerable question has a verbatim *evidence passage*. A retrieved chunk is relevant if it comes from the evidence's document and contains the passage (normalised for whitespace, case and Unicode).
- Each strategy retrieves 5 candidates and the first 3 are scored, which is what the generator would see. `hybrid_rerank` reranks 10 candidates.
- All three strategies run for every question in one run, with the order rotated per question, so that slow periods do not favour one strategy.
- The documents are downloaded from their original URLs and verified against pinned SHA-256 checksums.

**Results** (stored run of 2026-12-21, from [`results_public_rerank.json`](backend/evaluation/benchmark/results_public_rerank.json) and [`results_summary.json`](backend/evaluation/benchmark/results_summary.json))

| Metric (80 answerable questions) | Dense | Hybrid | Hybrid + Rerank |
|---|---:|---:|---:|
| Retrieval hit rate (relevant chunk in top 3) | 78.75% (63/80) | 83.75% (67/80) | 91.25% (73/80) |
| Precision@3 | 0.283 | 0.308 | 0.329 |
| MRR | 0.704 | 0.735 | 0.798 |
| Average retrieval latency | 979 ms | 1,029 ms | 1,902 ms |
| Median retrieval latency | 961 ms | 1,037 ms | 1,928 ms |
| of which reranking (average over 89 reranked queries) | - | - | 898 ms |
| Unanswerable questions that returned no context (of 12) | 3/12 | 3/12 | 3/12 |
| Fallbacks to another strategy | 0 | 0 | 0 |

Hit rate by question type:

| Question type | n | Dense | Hybrid | Hybrid + Rerank |
|---|---:|---:|---:|---:|
| exact_term | 12 | 83.3% | 91.7% | 91.7% |
| definition | 8 | 62.5% | 75.0% | 100.0% |
| detail | 45 | 73.3% | 82.2% | 88.9% |
| numeric | 5 | 100.0% | 100.0% | 100.0% |
| paraphrase | 10 | 100.0% | 80.0% | 90.0% |

Per-question differences on the 80 answerable questions (derived from the stored per-question results; exact two-sided sign test, ties excluded, no correction for multiple comparisons):

| Comparison | Hit gained / lost | p (hit) | MRR better / worse | p (MRR) | Questions unchanged |
|---|---:|---:|---:|---:|---:|
| Hybrid vs Dense | +6 / -2 | 0.289 | 12 / 4 | 0.077 | 62 |
| Hybrid + Rerank vs Dense | +12 / -2 | 0.013 | 18 / 6 | 0.023 | 54 |
| Hybrid + Rerank vs Hybrid | +8 / -2 | 0.109 | 14 / 9 | 0.405 | 54 |

**How to read this**

- On this benchmark `hybrid_rerank` had the highest hit rate and MRR, and `hybrid` was ahead of `dense`.
- The difference between `hybrid_rerank` and `dense` is unlikely to be chance by the sign test (p = 0.013 for hit, 0.023 for MRR). The differences between `hybrid` and `dense`, and between `hybrid_rerank` and `hybrid`, are not significant at the 0.05 level (smallest p = 0.077).
- The gain from reranking came with 898 ms of added latency per query on average on the reference CPU.
- In this run, reranking did not change whether unanswerable questions returned context: 9 of the 12 returned context for every strategy.

**Caveats (please read before quoting these numbers)**

- One run on one CPU-only machine. There are no repeated runs and no confidence intervals.
- The 92 questions were written for this project with AI assistance, and while the text was in view. Wording overlap between question and passage probably favours BM25 and the cross-encoder over dense retrieval. The evidence passages are checked mechanically, but there was no independent human annotation.
- Two document types only (three IETF RFCs and one style guide), all English and technical. Results may not transfer to other documents.
- A fix to the hybrid term-coverage rule was informed by this question set, so the hybrid numbers are not fully held-out.
- The benchmark does not measure answer quality, faithfulness or refusal by the language model.
- The environment of the stored run was reconstructed after the fact ([`ENVIRONMENT.md`](backend/evaluation/benchmark/ENVIRONMENT.md)).

**Reproduce it**

```bash
cd backend
python evaluation/benchmark/fetch_documents.py      # download + verify the documents
# start the backend on a separate collection (see the benchmark README), then:
python evaluation/benchmark/ingest_benchmark.py
python evaluation/compare_retrieval.py --questions evaluation/benchmark/questions_public.json \
  --output evaluation/benchmark/my_results.json
```

The full steps, including the separate benchmark collection and the validation command, are in the [benchmark README](backend/evaluation/benchmark/README.md).

---

## Evidence and Retrieval Inspector

RAGLab exposes retrieved evidence instead of hiding the retrieval process behind the generated answer.

### Source evidence

Each answer can display numbered source entries containing:

- source document
- page number when available
- chunk index
- retrieval score
- relevant passage from the retrieved chunk

Source numbering is generated structurally from the retrieved results in the frontend. The language model is not asked to invent or generate citation numbers.

This provides a direct connection between the generated answer and the document evidence used to produce it.

### Retrieval Inspector

RAGLab also provides a technical retrieval inspector for understanding why particular chunks were selected.

For retrieved chunks, the inspector can show:

- query
- source document
- page
- chunk index
- semantic similarity
- lexical boost
- final score
- relevance threshold
- whether the chunk was selected

This makes it possible to inspect **how retrieval decisions were made before the context was passed to the generator**.

For `hybrid` and `hybrid_rerank` results the inspector also shows the dense rank, the BM25 rank, the BM25 and RRF scores and, after reranking, the cross-encoder score and the rank before reranking. The interface also shows which strategy actually served a request and any fallback note.

---

## Persistent Knowledge Base

RAGLab uses local persistent Qdrant storage.

This means indexed documents remain available after restarting the backend.

The knowledge base supports multiple documents simultaneously. Retrieval can search across the complete collection or optionally be restricted to a specific document.

Documents are identified using a SHA-256 hash of their contents, allowing duplicate uploads to be detected without unnecessarily re-embedding the same document.

The knowledge base also supports document management operations such as:

- listing indexed documents
- displaying document and chunk information
- detecting duplicate uploads
- deleting individual documents and their associated vectors

This allows the knowledge base to be maintained throughout the document lifecycle rather than treating ingestion as a one-time operation.

### Ingestion behaviour

- **Limits:** uploads larger than `MAX_UPLOAD_BYTES` (25 MB) are rejected with HTTP 413 while being read, so an oversized file is never held in memory in full. `chunk_size` must be between 1 and `MAX_CHUNK_SIZE` (8000) characters and `chunk_overlap` must be 0 or more and less than `chunk_size`; otherwise the request is rejected with HTTP 400.
- **Blank chunks** (whitespace only) are skipped before indexes are assigned.
- **All-or-nothing indexing:** chunks are embedded first and written once. An embedding failure returns HTTP 502 naming the failing chunk and writes nothing; unexpected embedding errors return a generic message and are logged on the server with the details.
- **Cleanup:** if the write fails, RAGLab removes what the request may have written, but only when the duplicate check confirmed that the document did not exist before. If that check itself failed, nothing is deleted.
- **Concurrent uploads of the same document** are serialised per document, so the second one waits and then reports the document as already indexed. This protection works within one backend process, which is the supported setup because local Qdrant allows one process at a time.
- **Not covered:** deleting a document while the same document is being ingested is not synchronised with the ingest.

---

## Tamper-Evident Audit Trail

RAGLab maintains a local activity log for important knowledge-base and RAG operations.

The audit trail uses a hash-chained JSONL format. Each event stores:

- timestamp
- event type
- document ID when applicable
- event details
- previous event hash
- current event hash

Each event's SHA-256 hash is calculated from its canonicalized event contents, including the hash of the previous event. This creates a verifiable chain between consecutive events.

Currently recorded operations include:

- document indexing
- duplicate document detection
- document deletion
- RAG queries

The audit log can be independently verified to detect modifications to previously recorded events.

Audit logging is deliberately isolated from the main workflow: an audit logging failure does not prevent the underlying document or RAG operation from completing.

The verification routine (`verify_activity_log` in `backend/app/services/activity_log.py`) is covered by tests but is not exposed through the API or the interface.

---

## Answer grounding check

After an answer is generated, RAGLab runs a deterministic, model-free check (`backend/app/services/grounding.py`, wired in by `grounding_adapter.py`). It looks at **terms**: names, acronyms, numbers, dates and `[Source N]` citation numbers.

- **Premise check:** the question's terms against *all* retrieved chunks.
- **Answer check:** the answer's terms and citations against the chunks the model was actually shown.
- **Statuses:** `supported` ("terms found in sources"), `warning` ("evidence needs review"), `rejected` ("evidence check failed") and `not_checked` (for example a pure refusal). Findings list each missing term or bad citation. The chat shows the status as a badge.
- **Mode:** `GROUNDING_MODE` is `warn` by default (report only), or `off`. `enforce` is accepted but currently behaves exactly like `warn`: **the answer is never changed or hidden.** The check fails open: an internal error becomes `not_checked`.

**What `supported` means:** the checked terms are present in the evidence. It does **not** mean the answer is true or entailed by the evidence. An answer that rearranges facts that are all in the evidence ("Aldrin was the first to step onto the Moon") passes, and so does a wrong answer with no names, numbers or dates. Known false rejections include acronym expansion ("JSON Web Token" against "JWT"), ordinal words, two-digit years and slash dates.

**How it was evaluated (development split only).** A hand-labelled grounding dataset lives in `backend/evaluation/grounding/` (46 frozen seed cases, plus 179 more in development and test files; the test file is held out and has not been run). On the 92 non-ambiguous *development* cases, `metrics_m3.py` compares the flag (status `warning` or worse) with the truth label:

| | Precision | Recall | Specificity |
|---|---:|---:|---:|
| Grounding checker | 0.89 (95% CI 0.75-0.96) | 0.52 (0.39-0.64) | 0.87 |
| Naive lexical baseline | 0.85 (0.74-0.92) | 0.76 (0.64-0.85) | 0.73 |

Read this carefully: the checker is usually right when it flags, but it misses about half of the problem answers (it cannot see negations, swapped entities or invented lowercase words). The development cases were written by the author and deliberately include the checker's known blind spots, and labels are single-author plus an AI blind review, so these numbers show agreement with labels, not performance on real answers, and not an improvement. Run it with `python -I -X utf8 evaluation/grounding/metrics_m3.py` from `backend/`.

---

## Evaluation

RAGLab has two evaluation tools with different purposes.

| | Evaluation dashboard | Retrieval benchmark |
|---|---|---|
| Where | Evaluation view of the UI, `POST /api/evaluation/run` | `backend/evaluation/compare_retrieval.py` and `backend/evaluation/benchmark/` |
| Questions | 10 (9 answerable, 1 unanswerable) in `backend/evaluation/questions.json`, written for the author's own knowledge base | 92 over public documents (80 answerable), published with the repository |
| Measures | Retrieval hit, expected terms in the generated answer, refusal, per-question latency | Retrieval only: hit rate, Precision@3, MRR, retrieval latency, per-question wins and losses |
| Uses the language model | Yes, so a run takes minutes | No, so a run takes a few minutes in total |
| Reproducible by others | No (needs the author's documents) | Yes (see the benchmark README) |

The dashboard evaluates whether relevant sources were retrieved, whether expected terms appear in the generated answer (keyword matching, not a semantic judgement), whether the system refuses an unsupported question, and latency. It can be run for any of the three retrieval strategies. Each case has a timeout so that a stalled local generation cannot block the run.

The grounding check has its own offline evaluation (see [Answer grounding check](#answer-grounding-check)); it is not part of the dashboard.

Evaluation experiments showed that relevant document chunks could be retrieved successfully even when the lightweight Gemma 3 1B model did not always reproduce all expected terms in its final answer. This distinction between **retrieval quality** and **generation quality** is surfaced in the evaluation diagnostics.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React, TypeScript, Vite |
| Styling | Tailwind CSS |
| Icons | Lucide React |
| Backend | Python, FastAPI |
| Validation | Pydantic |
| PDF Processing | PyMuPDF |
| DOCX Processing | python-docx |
| Embeddings | Ollama + `nomic-embed-text` |
| LLM | Ollama + `gemma3:1b` |
| Vector Database | Qdrant (embedded, local) |
| Lexical retrieval | Custom Okapi BM25 |
| Reranking (optional) | FastEmbed + `Xenova/ms-marco-MiniLM-L-6-v2` (ONNX) |
| Testing | Pytest |
| CI | GitHub Actions (backend tests with and without the optional reranker, frontend lint and build) |

---

## Local setup

### Prerequisites

- Python 3 and `pip`. CI uses Python 3.12; other versions are not tested.
- Node.js and `npm`. CI uses Node.js 20; other versions are not tested.
- [Ollama](https://ollama.com), running locally.
- About 16 GB of RAM is comfortable. RAGLab is developed and benchmarked on a CPU-only laptop (Intel i3-1215U, 16 GB).

### 1. Clone the repository

```bash
git clone https://github.com/palakchiraniya03/raglab.git
cd raglab
```

### 2. Set up the backend

```bash
cd backend
python -m venv venv
```

Activate it: `venv\Scripts\activate` on Windows (PowerShell), `source venv/bin/activate` on macOS / Linux. Then:

```bash
pip install -r requirements.txt
```

### 3. Install the local Ollama models

```bash
ollama pull nomic-embed-text
ollama pull gemma3:1b
ollama list
```

### 4. Start the backend

From the `backend` directory:

```bash
uvicorn app.main:app --reload --port 8000
```

The API is at `http://127.0.0.1:8000` and the interactive Swagger documentation at `http://127.0.0.1:8000/docs`. Data is stored locally under `backend/qdrant_data/`, `backend/bm25_index/` and `backend/activity_logs/` (all git-ignored). Local Qdrant allows only one backend process at a time, and the frontend currently expects the backend at `http://localhost:8000`.

### 5. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open the local Vite URL shown in the terminal (by default `http://localhost:5173`).

### Optional reranker installation

The `hybrid_rerank` strategy needs one extra package. The default install does not include it, and dense and hybrid retrieval work without it.

```bash
cd backend
pip install -r requirements-rerank.txt
```

- The first reranked query downloads the cross-encoder model (about 80 MB) into FastEmbed's cache folder (change it with `RERANK_CACHE_DIR`). After that the model is loaded from the cache; this has not been verified with the network disabled.
- In the benchmark, reranking 10 candidates added about 898 ms per query on the reference CPU. During development the backend process grew by roughly 110 MB when the model was first loaded and by about 190 MB after further reranked queries (informal single measurements, not part of the stored benchmark).
- `GET /api/retrieval/rerank/status` reports whether FastEmbed is installed and whether the model is loaded, without loading it.
- Without the package, `hybrid_rerank` requests are answered by `hybrid` and the response says so.

### Running the tests

```bash
cd backend
python -m pytest tests -q
```

The suite (709 tests at the time of writing) runs without Ollama or Qdrant services: external calls are mocked, and the real reranker model is never loaded. CI runs it twice, with and without `requirements-rerank.txt`. Frontend checks:

```bash
cd frontend
npm run lint
npm run build
```

---

## Configuration

Settings are read from environment variables or a `backend/.env` file (`backend/.env.example` is a starting point and lists only some of them). Defaults are defined in [`backend/app/config.py`](backend/app/config.py).

| Setting | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |
| `GENERATION_MODEL` | `gemma3:1b` | Answer-generation model |
| `OLLAMA_TIMEOUT` | `120.0` | Generation timeout (seconds) |
| `QDRANT_COLLECTION` | `raglab_documents` | Qdrant collection name |
| `RETRIEVAL_STRATEGY` | `dense` | Default strategy: `dense`, `hybrid` or `hybrid_rerank` |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.50` | Minimum final score for a dense result |
| `RAG_MAX_CONTEXT_CHUNKS` | `3` | Chunks passed to the generator |
| `LEXICAL_BOOST_WEIGHT` | `0.07` | Weight of the lexical boost in dense scoring |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `HYBRID_CANDIDATE_POOL` | `20` | Candidates taken from each retriever before fusion |
| `HYBRID_MIN_TERM_COVERAGE` | `0.5` | Term coverage required of BM25-only candidates (0 or less disables the rule) |
| `BM25_K1`, `BM25_B` | `1.5`, `0.75` | BM25 parameters |
| `BM25_INDEX_PATH` | `bm25_index/index.json` | BM25 index file (relative to `backend/`) |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Cross-encoder model |
| `RERANK_CANDIDATES` | `10` | Fused candidates passed to the reranker |
| `RERANK_CACHE_DIR` | unset | Model cache folder (FastEmbed default when unset) |
| `RERANK_RETRY_SECONDS` | `60.0` | Wait before retrying after a failed model load |
| `GROUNDING_MODE` | `warn` | Grounding check: `off`, `warn` or `enforce` (`enforce` currently behaves like `warn`) |
| `MAX_UPLOAD_BYTES` | `26214400` (25 MB) | Largest accepted upload (HTTP 413 above it) |
| `MAX_CHUNK_SIZE` | `8000` | Largest accepted `chunk_size` (characters) |
| `CORS_ORIGINS` | localhost ports 5173 and 5174 | Allowed browser origins (JSON list) |
| `PROJECT_NAME`, `API_PREFIX` | `RAGLab`, `/api` | Application name and route prefix |

---

## API

All routes are under `/api`. Interactive documentation is served at `/docs` while the backend runs.

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Health check |
| `GET /api/documents` | List indexed documents (`document_id`, `filename`, `file_type`, `chunk_count`) |
| `POST /api/documents/ingest` | Upload and index a document (multipart form, see below) |
| `GET /api/documents/{document_id}/chunks` | List the chunks of a document |
| `DELETE /api/documents/{document_id}` | Delete a document and its vectors (404 if unknown) |
| `POST /api/retrieval/search` | Retrieve chunks without generating an answer |
| `GET /api/retrieval/bm25/status` | State of the BM25 index |
| `POST /api/retrieval/bm25/rebuild` | Rebuild the BM25 index from Qdrant (503 if it cannot) |
| `GET /api/retrieval/rerank/status` | Whether FastEmbed is installed and the model loaded (never loads it) |
| `POST /api/generation/generate` | Generate text from a prompt with the local model |
| `POST /api/rag/ask` | Answer a question from the knowledge base |
| `POST /api/evaluation/run?strategy=` | Run the 10-question evaluation dashboard set |

### `POST /api/documents/ingest`

Multipart form fields: `file` (required: `.pdf`, `.txt`, `.md` or `.docx`), `chunk_size` (default 1000) and `chunk_overlap` (default 150).

| Status | Meaning |
|---|---|
| 200 | Indexed, or already indexed (`already_indexed: true`, nothing is re-embedded) |
| 400 | Missing file name, unsupported type, empty file, or invalid `chunk_size` / `chunk_overlap` |
| 413 | Upload larger than `MAX_UPLOAD_BYTES` |
| 422 | The document could not be parsed, or contained no usable text |
| 502 | Embedding failed (Ollama unreachable, model missing, or an unexpected error) |
| 500 | Vector storage failed |

The response contains `document_id`, `filename`, `file_type`, `total_characters`, `total_chunks`, `embedded_chunks`, `collection`, `chunks` and `already_indexed`.

### `POST /api/retrieval/search` and `POST /api/rag/ask`

```json
{
  "query": "What is the Laplacian matrix?",
  "top_k": 5,
  "document_id": null,
  "strategy": "hybrid"
}
```

- `strategy` is optional (`dense`, `hybrid` or `hybrid_rerank`; any other value is rejected with 422). When omitted, `RETRIEVAL_STRATEGY` is used.
- `document_id` optionally restricts the search to one document.
- `/api/rag/ask` also accepts `operation`: `ask` (default) or `compare`.
- Responses report `retrieval_strategy` (the strategy that actually served the request, which can differ from the requested one after a fallback), `retrieval_note` (the reason for a fallback), and latencies. `/api/rag/ask` returns `answer`, `sources`, `reproducibility` (prompt, model, temperature) and `grounding` (null when `GROUNDING_MODE` is `off` or `operation` is `compare`). Each source carries its scores and, depending on the strategy, `dense_rank`, `bm25_rank`, `bm25_score`, `rrf_score`, `rerank_score`, `rerank_rank` and `hybrid_rank`.
- Many error responses currently include the underlying exception text. This is acceptable for local use and would need tightening before any wider exposure.

---

## Project Structure

```text
RAGLab/
├── .github/workflows/ci.yml          CI: backend tests (with and without reranker), frontend lint, test, build
├── backend/
│   ├── app/
│   │   ├── api/                      documents, retrieval, generation, rag, evaluation routes
│   │   ├── services/
│   │   │   ├── parsing.py            PDF / DOCX / TXT / MD text extraction
│   │   │   ├── chunking.py           character chunking
│   │   │   ├── embeddings.py         Ollama embeddings
│   │   │   ├── vector_storage.py     embedded Qdrant
│   │   │   ├── bm25.py               Okapi BM25
│   │   │   ├── bm25_store.py         persisted BM25 index kept in sync with Qdrant
│   │   │   ├── fusion.py             Reciprocal Rank Fusion
│   │   │   ├── reranker.py           optional cross-encoder reranker (lazy, with fallback)
│   │   │   ├── retrieval.py          dense / hybrid / hybrid_rerank strategies
│   │   │   ├── generation.py         Ollama generation
│   │   │   ├── grounding.py          term-presence grounding checks (pure functions)
│   │   │   ├── grounding_adapter.py  runs the checks on the right evidence for /rag/ask
│   │   │   ├── evaluation.py         evaluation dashboard logic
│   │   │   └── activity_log.py       hash-chained audit log
│   │   ├── config.py                 settings
│   │   ├── schemas.py                Pydantic models
│   │   └── main.py
│   ├── evaluation/
│   │   ├── evaluate.py               evaluation CLI
│   │   ├── questions.json            10-question dashboard set
│   │   ├── compare_retrieval.py      retrieval comparison across strategies
│   │   ├── grounding/                grounding evaluation: labelling spec, datasets, contract runner, metrics
│   │   ├── experiment_lexical_boost.py
│   │   └── benchmark/                92-question public benchmark: questions, lock file, scripts, stored results
│   ├── tests/
│   ├── requirements.txt
│   ├── requirements-rerank.txt       optional: enables hybrid_rerank
│   └── .env.example
├── frontend/
│   └── src/                          App.tsx (chat and state), components/, types.ts, utils/, config.ts
├── docs/
├── .gitignore
├── CLAUDE.md                         project context for AI coding sessions
└── README.md
```

---

## Limitations and future work

**Known limitations**

- **Answer quality is not measured well.** The dashboard checks for expected keywords, not faithfulness. A term-presence grounding check runs on every answer (see above) but it does not verify truth or entailment, and there is no hallucination metric or evaluation on real model answers. The 1B generation model is small; refusal depends on retrieval returning nothing and on the model following instructions (9 of 12 unanswerable benchmark questions still retrieved context).
- **Benchmark scope.** One run, two document types, author-written questions (see the caveats above). Retrieval metrics only.
- **Single process, local use.** Embedded Qdrant allows one process, and the BM25 index lives in memory. There is no authentication or rate limiting; CORS allows only localhost origins. Several error responses include raw exception text. The frontend expects the backend at `http://localhost:8000` unless `VITE_API_BASE` is set at build time (for example in `frontend/.env.local`).
- **Ingestion.** Embedding is sequential, about 1-1.5 seconds per chunk on the reference CPU (from the ingestion logs of the benchmark documents), and the interface shows no progress. Chunking is by characters, not by sentences or headings. Scanned PDFs are not OCR'd. Uploading a changed version of a file creates a new document (documents are identified by content hash; there is no update operation). Text files that are not valid UTF-8 are decoded with undecodable bytes dropped.
- **Deleting a document during its own ingestion** is not synchronised.

**Possible future work**

- Answer-quality evaluation on real model answers (the grounding check has so far only been evaluated on hand-written cases), independent annotation, and a decision on whether grounding should ever block an answer (not approved).
- Ingestion progress reporting and batching.
- Sentence- or structure-aware chunking, measured against the current chunker.
- Repeated benchmark runs with confidence intervals, and more document types.
- Further frontend work: state management is still concentrated in `App.tsx`, and chat history lives in browser `localStorage`.

---

## Earlier experiments

These experiments were run on a small knowledge base of the author's own documents before the hybrid retrieval work and the public benchmark. They are small-scale (single queries, or the 10-question dashboard set). Their numbers were not re-measured on the 92-question benchmark and are not comparable with it.

### Experiment 1 — Retrieval `top_k`

The same query was tested with:

```text
top_k = 1
top_k = 3
top_k = 5
```

Increasing `top_k` retrieved more context but also introduced less relevant chunks.

For the tested query, the first result contained the exact definition while later results increasingly contained unrelated material.

**Conclusion:** RAGLab retains a small context size rather than blindly passing many retrieved chunks to the generator.

---

### Experiment 2 — Chunk Size

The document chunking strategy was examined using different chunk sizes:

```text
500 characters
1000 characters
1500 characters
```

The existing configuration:

```text
1000 character chunks
150 character overlap
```

was retained because it preserved relevant passages effectively for the tested document.

No unnecessary change was made to the production configuration based on this experiment.

---
### Experiment 3 — Generation Model Comparison

RAGLab was evaluated with two locally hosted generation models using the same 10-question benchmark, document knowledge base, retrieval pipeline, and answer-evaluation framework.

#### Observed Results

| Metric | Gemma 3:1b | Llama 3.1:8b |
|---|---:|---:|
| Answer success | 7/9 | 7/9 |
| Retrieval success | 9/9 | 9/9 |
| Average latency | 17.55 s/query | 81.26 s/query |
| Generation timeouts | Not reported in the baseline | 2 |

The benchmark contains nine answerable questions and one intentionally unanswerable question. Answer success is measured over the nine answerable questions; refusal success is assessed separately.

#### Observations

- Both models achieved the same observed answer success and retrieval success in these runs.
- Llama 3.1:8b had substantially higher latency on the CPU-based development machine.
- The Llama run timed out on q01 (adjacency matrix) and q06 (Breadth-First Search), despite a successful model warm-up.
- Retrieved sources were preserved for timed-out cases so that retrieval performance could be distinguished from generation failures.
- Acceptable BFS terminology was expanded to recognize common wording variants. This changes answer matching criteria and should not be interpreted as an improvement in the model's actual answer quality.

#### Decision

Gemma 3:1b remains the default generation model because it achieved the same observed answer success with substantially lower latency in these experiments.

These results are specific to the tested benchmark and hardware. They do not establish that one model is universally more accurate than the other.

#### Limitations

The benchmark is small, and generation latency varies with local model loading and CPU inference. A timeout means an answer could not be fully evaluated; it does not establish whether the answer would ultimately have been correct.
---
### Retrieval Parameter Tuning

RAGLab exposes several retrieval parameters that control how candidate
chunks are selected and passed to the generation model.

| Parameter | Current Value | Purpose |
|---|---:|---|
| `top_k` | 5 | Number of candidate chunks initially retrieved from Qdrant |
| `LEXICAL_BOOST_WEIGHT` | 0.07 | Small bonus for lexical overlap with the query |
| `RETRIEVAL_SCORE_THRESHOLD` | 0.50 | Minimum final score required for a chunk to be retained |
| `RAG_MAX_CONTEXT_CHUNKS` | 3 | Maximum number of selected chunks passed to the generation model |

#### Lexical Boost Experiment

*Scope: this table comes from the earlier small experiment set described above (dense retrieval only), not from the 92-question benchmark.*

We evaluated different lexical boost weights while keeping the
knowledge base, embedding model, top-k, threshold, and relevance
criteria fixed.

| Lexical Weight | Retrieval Hit Rate | Precision@K | MRR |
|---:|---:|---:|---:|
| 0.00 | 100.0% | 0.741 | 1.000 |
| 0.03 | 100.0% | 0.741 | 1.000 |
| 0.05 | 100.0% | 0.741 | 1.000 |
| 0.07 | 100.0% | 0.741 | 1.000 |
| 0.10 | 100.0% | 0.778 | 1.000 |

The experiment showed that retrieval remained stable across the tested
weights. The current value of 0.07 is retained as a conservative
lexical contribution so that semantic similarity remains the dominant
retrieval signal. The experiment also showed that 0.10 improved
Precision@K on this benchmark, demonstrating that the lexical weight
is a tunable parameter rather than a universally optimal value.

#### Context Size

RAGLab initially retrieves up to 5 candidate chunks from Qdrant,
filters and ranks them, and passes at most 3 selected chunks to the
generation model. This provides enough context for multi-chunk and
multi-document reasoning while limiting unnecessary context for the
lightweight Gemma 3 1B model.

#### Retrieval Threshold

A final-score threshold of 0.50 is used to discard weak retrieval
results before generation. This is an empirically chosen, tunable
parameter rather than a universally optimal value. It also allows the
system to refuse questions when no sufficiently relevant document
evidence is found.

---

## Design Principles

RAGLab intentionally follows a few principles:

### Local-first

Documents, embeddings, vector storage, and generation can all run locally.

### Inspectable

The system exposes retrieval information rather than treating RAG as a black box.

### Modular

Parsing, chunking, embeddings, retrieval, generation, and API layers are separated so individual components can be experimented with independently.

### Lightweight

The system is designed to work with relatively lightweight local models and does not require a large cloud infrastructure stack.

### Experiment-driven

Changes to retrieval and generation behavior are tested on real document data rather than being added only for complexity.

---

## Status

RAGLab supports the complete local RAG workflow (document, parsing, chunking, embeddings, Qdrant and BM25, retrieval, context selection, Gemma 3 1B, answer with sources), three retrieval strategies compared on a reproducible public benchmark, an optional reranker, and a report-only grounding check evaluated on a development set. See [Limitations and future work](#limitations-and-future-work) for what is not covered.
