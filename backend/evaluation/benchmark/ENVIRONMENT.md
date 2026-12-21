# Environment of the stored benchmark run (reconstructed)

**This record was reconstructed after the run.** The results file
(`results_public_rerank.json`) stores only the command-line settings, not the
environment, so everything below was collected afterwards from the same machine and the
repository. Each row says how it is known. Treat rows marked *assumed* as unverified.

| Item | Value | How it is known |
|---|---|---|
| Run date | 2026-12-21 | Modification time of the results file (18:56, UTC+05:30) |
| Code | Retrieval and reranking logic as committed in `e94caab` ("Add optional hybrid_rerank strategy") | The run was made from the working tree that became that commit. The exact tree was not recorded. *Assumed* equal to the commit for retrieval code. |
| Machine | Intel Core i3-1215U (CPU only), 15.7 GB RAM, Windows 11 Home | Queried from the machine; the run used no GPU |
| Python | 3.12.4 | Python of the benchmark virtual environment created on the same machine. The server log does not name its environment, so that this environment started the run is an inference. *Assumed*. |
| Key packages | `fastapi 0.110.0`, `qdrant-client 1.8.0`, `httpx 0.27.0`, `fastembed 0.10.0`, `onnxruntime 1.32.0`, `numpy 2.5.5` | Installed versions in that virtual environment, which was built from `requirements.txt` plus `fastembed`. At the time of the run FastEmbed was still listed in `requirements.txt`; it was moved to the optional `requirements-rerank.txt` afterwards, with the same pin (`fastembed==0.10.0`). That this environment started the run is assumed, as above. |
| Embedding model | Ollama `nomic-embed-text:latest`, digest `0a109f422b47` | Read from the local Ollama after the run. *Assumed* unchanged since the run. |
| Cross-encoder | `Xenova/ms-marco-MiniLM-L-6-v2` through FastEmbed (ONNX, CPU) | Application default (`RERANK_MODEL`). The downloaded model revision was not recorded. |
| Generation model | Not used | The comparison is retrieval-only (`/api/retrieval/search`) |
| Chunking | 1000 characters, overlap 150 | Defaults used by `ingest_benchmark.py`. Re-chunking the checksummed documents with the application's `chunk_text` gives 199 chunks (PEP 8: 60, RFC 6902: 31, RFC 7519: 74, RFC 8259: 34), the same counts as the ingestion console output of the run. |
| Knowledge base | A separate collection (`raglab_benchmark`) with its own BM25 index file, containing only the four benchmark documents | Procedure in `ingest_benchmark.py`; the personal knowledge base was not involved |
| Retrieval settings | `top_k=5`, `context_k=3`, `RERANK_CANDIDATES=10`, `HYBRID_CANDIDATE_POOL=20`, `RRF_K=60`, `HYBRID_MIN_TERM_COVERAGE=0.5`, `LEXICAL_BOOST_WEIGHT=0.07`, `RETRIEVAL_SCORE_THRESHOLD=0.50` | `top_k`/`context_k` from the results file; the rest are the application defaults. *Assumed* that no environment override was active. |
| Run protocol | All three strategies per question in one run, with the strategy order rotated per question | `compare_retrieval.py` (interleaved) |
| Runs | 1 | No repeated runs, so no run-to-run variance is known |

## Not recorded

The git commit hash at run time, the exact Ollama version, CPU frequency and power
mode, background load, and hashes of the installed packages.

## What to expect when you reproduce it

Retrieval metrics (hit rate, P@3, MRR) come from deterministic components and should
match the stored numbers closely when the same documents, chunking, embedding model and
settings are used. Small differences are possible if the embedding model build differs.
Latencies depend on the machine and will differ.
