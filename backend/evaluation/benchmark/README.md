# Public retrieval benchmark

A 92-question retrieval benchmark over four public technical documents. It compares
RAGLab's three retrieval strategies (`dense`, `hybrid`, `hybrid_rerank`) with the same
questions, the same chunks and the same relevance rule. It measures **retrieval only**:
no answer generation is involved, so a full run takes minutes, not hours.

## Files

| File | In Git | Purpose |
|---|---|---|
| `questions_public.json` | yes | The 92 questions with their evidence passages |
| `documents.lock.json` | yes | Source URL, size and SHA-256 of each document |
| `fetch_documents.py` | yes | Downloads the documents and verifies them against the lock file |
| `ingest_benchmark.py` | yes | Indexes the documents into a running backend (refuses to mix into a personal knowledge base) |
| `results_public_rerank.json` | yes | Full stored results of the run reported in the main README |
| `results_summary.json` | yes | Compact summary generated from it by `summarize_results.py` |
| `summarize_results.py` | yes | Builds or checks the summary |
| `ENVIRONMENT.md` | yes | Reconstructed record of the environment of the stored run |
| `docs/` | **no** | Local copies of the third-party documents, created by `fetch_documents.py` |
| any other file you create here (for example your own results) | **no** | Ignored by `.gitignore` |

The documents are third-party texts. They are downloaded from their original sources and
are not stored in this repository.

## Questions

| Type | Count | Example of what it tests |
|---|---:|---|
| `detail` | 45 | A specific fact stated in one passage |
| `exact_term` | 12 | A literal term or identifier |
| `paraphrase` | 10 | The question does not reuse the passage's wording |
| `definition` | 8 | What something is or means |
| `numeric` | 5 | A number or limit |
| `unanswerable` | 12 | Not answered by the documents (used to count how often retrieval still returns context) |

80 questions are answerable: `rfc7519.txt` 24 evidence passages, `pep-0008.txt` 23,
`rfc8259.txt` 18, `rfc6902.txt` 15.

**How the questions were made.** They were written for this project with AI assistance by
reading the documents, and each answerable question carries a verbatim *evidence passage*
and the document it comes from. The evidence is checked mechanically (below). There was
no independent human annotation and no inter-annotator agreement. Because the questions
were written while reading the text, wording overlap between question and passage is
likely to favour lexical and cross-encoder methods over dense retrieval.

## Relevance rule and metrics

A retrieved chunk is relevant if it comes from the evidence's document and contains the
evidence passage (whitespace, case and Unicode normalised). This does not depend on
chunk ids, page numbers or chunk size.

Each strategy retrieves the top 5 candidates, like `/api/rag/ask`, and only the first 3
(`RAG_MAX_CONTEXT_CHUNKS`) are scored, which is what the generator would see.

- **Hit rate**: share of answerable questions with at least one relevant chunk in the top 3.
- **Precision@3**: relevant chunks among the returned top 3, averaged over answerable questions.
- **MRR**: reciprocal rank of the first relevant chunk, averaged over answerable questions.
- **Unanswerable with no context**: unanswerable questions for which retrieval returned nothing.
- **Latency**: wall-clock time of the retrieval request. For `hybrid_rerank` this includes reranking.

`hybrid_rerank` always reranks the same 10 fused hybrid candidates. All strategies run
for each question, with the strategy order rotated, so that slow periods do not favour one
strategy. Pairwise differences use an exact two-sided sign test on per-question wins and
losses, with ties excluded.

## Reproduce it

Run everything from the `backend/` folder. You need Ollama with `nomic-embed-text`
(see the main README) and the backend dependencies. For the third strategy also install
`requirements-rerank.txt`.

```bash
# 1. Download and verify the documents (standard library only)
python evaluation/benchmark/fetch_documents.py
```

Start the backend on a **separate collection and BM25 index**, so your own knowledge base
is not touched. Local Qdrant allows one process at a time, so stop any other backend first.

```powershell
# PowerShell
$env:QDRANT_COLLECTION = "raglab_benchmark"
$env:BM25_INDEX_PATH   = "bm25_index/benchmark_index.json"
uvicorn app.main:app --port 8000
```

```bash
# bash
QDRANT_COLLECTION=raglab_benchmark BM25_INDEX_PATH=bm25_index/benchmark_index.json \
  uvicorn app.main:app --port 8000
```

In a second terminal, from `backend/`:

```bash
# 2. Index the four documents (about 199 chunks; embedding is slow on CPU, several minutes)
python evaluation/benchmark/ingest_benchmark.py

# 3. Check that every evidence passage exists in the indexed chunks
python evaluation/compare_retrieval.py --questions evaluation/benchmark/questions_public.json --validate

# 4. Run the comparison (about 6 minutes on the reference CPU; write to your own file)
python evaluation/compare_retrieval.py --questions evaluation/benchmark/questions_public.json \
  --output evaluation/benchmark/my_results.json

# 5. Summarise your run
python evaluation/benchmark/summarize_results.py --results evaluation/benchmark/my_results.json \
  --output evaluation/benchmark/my_summary.json
```

If `requirements-rerank.txt` is not installed, `hybrid_rerank` falls back to `hybrid` and
the report prints a warning with the number of fallbacks. Those queries are not counted as
reranked. Use `--strategies dense,hybrid` to compare only the first two.

Compare your summary with `results_summary.json`. Retrieval metrics should be close;
latencies depend on your machine. Please do not overwrite `results_public_rerank.json`,
which is the stored reference run (`ENVIRONMENT.md` describes its environment).

## Stored results

The reference run is `results_public_rerank.json`; `results_summary.json` repeats its
aggregates and adds the pairwise counts. The table in the main README is taken from them.

## Limitations

- One run on one CPU-only machine, no repeated runs and no confidence intervals.
- 80 answerable questions over two kinds of text (three IETF RFCs and one style guide),
  all English and technical. The result need not generalise to other documents.
- AI-assisted question writing with mechanical but not human validation of the evidence.
- Retrieval only. It says nothing about answer quality, faithfulness or refusal behaviour.
- The reranker does not affect the unanswerable questions: in this run 9 of the 12 still
  returned context for every strategy.
- Settings were chosen with earlier, smaller experiments. One fix to the hybrid term-coverage
  rule (a query such as "capital of Australia" returning sources) was informed by this question
  set, so the hybrid numbers are not fully held-out.
