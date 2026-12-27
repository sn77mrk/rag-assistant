# RAG Assistant v2: a production-style LLM service over your documents

[![ci](https://github.com/sn77mrk/rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/sn77mrk/rag-assistant/actions/workflows/ci.yml)

Grounded question answering and a **tool-calling agent** over uploaded documents, built as a service: hybrid retrieval with a cross-encoder reranker, an abstention gate calibrated on data, citations that are checked, an async FastAPI API with streaming, auth, rate limiting, caching, Prometheus metrics, structured logs, Docker, CI, and an evaluation + load-test harness that produces a report.

> v1 (LangChain prototype with five fixed workflows) is in the history: [commit 80fe6cc](https://github.com/sn77mrk/rag-assistant/tree/80fe6cc). v2 rewrites the internals without LangChain so every step is explicit, measured and tested.

```bash
bash run_all_mac.sh          # tests -> Ollama model -> evaluation on SQuAD -> load test -> results/REPORT.md
QUICK=1 bash run_all_mac.sh  # smaller samples
```

**Status:** the code, 34 tests and an offline run of the whole evaluation (synthetic data, no neural models) pass in CI. The run with real models on SQuAD has **not been done yet**, so there are no quality numbers here; `run_all_mac.sh` writes them to `results/REPORT.md`.

## Architecture

```
            upload (PDF / DOCX / TXT / MD)                       question
                      |                                              |
        loaders -> clean -> chunker (char offsets)          FastAPI (auth, rate limit, request id, metrics)
                      |                                              |
        +-------------+--------------+                 cache hit? --+-- yes -> cached answer
        |                            |                               | no
   BM25 inverted index    sentence embeddings (NumPy)      hybrid retrieval: BM25 + dense -> Reciprocal Rank Fusion
        +-------------+--------------+                               |
              copy-on-write index (persisted)           cross-encoder rerank -> drop injected chunks
                                                                     |
                                                 top score < calibrated threshold? -> abstain (no LLM call)
                                                                     |
                                               LLM (any OpenAI-compatible API: Ollama, vLLM, Groq, OpenAI)
                                                                     |
                                               answer with [n] citations -> citations validated
```

The **agent** (`POST /v1/agent`) gets the same retrieval as tools and decides itself what to call:
`search_documents`, `read_chunk`, `list_documents`, `calculator` (safe AST arithmetic). Arguments are validated against the JSON schemas, tool errors go back to the model so it can recover, a step limit stops loops, and a fallback parser handles small models that print the tool call as JSON text.

## API

| Method | Path | What |
| --- | --- | --- |
| POST | `/v1/documents` | upload a file (415 for unsupported types, 413 above the size limit) |
| GET / DELETE | `/v1/documents[/{id}]` | list / delete documents |
| POST | `/v1/search` | retrieval only (`mode`: bm25, dense, hybrid; `rerank`) |
| POST | `/v1/ask` | grounded answer with citations (cached) |
| POST | `/v1/ask/stream` | the same, streamed as Server-Sent Events |
| POST | `/v1/agent` | tool-calling agent with a full step trace |
| GET | `/health`, `/ready`, `/metrics` | liveness, readiness, Prometheus metrics |

Interactive docs at `/docs` after `uvicorn app.main:app --port 8000`.

## Engineering decisions

- **Hybrid retrieval + reranking.** BM25 catches exact names and numbers, embeddings catch paraphrases; Reciprocal Rank Fusion merges the two candidate lists without having to calibrate their scores, and a cross-encoder reorders the top candidates. The evaluation measures each piece separately.
- **Abstention before generation.** The top reranker score is calibrated on answerable vs not-in-the-collection questions (ROC-AUC and the threshold in the report). Below the threshold the service answers "I don't know based on the provided documents" without spending an LLM call.
- **Checked citations.** The model cites `[n]`; the service maps them to chunk ids and reports invalid ones. The evaluation checks that the cited chunk really contains the answer.
- **Concurrency.** Retrieval is CPU-bound, so it runs in a thread pool and never blocks the event loop. The index is copy-on-write: uploads build new structures and swap them in, so searches read a consistent snapshot without holding a lock (there is a test that searches while documents are added and deleted).
- **Resilience.** One pooled HTTP client, timeouts, retries with exponential backoff and jitter on 429 / 5xx / network errors, no retries on other 4xx, 503 to the client when the model is down, streaming errors sent as an SSE event.
- **Security.** API keys, per-key token-bucket rate limit, upload size and type limits, retrieved text treated as data (prompt-injection patterns are filtered out of the context and counted), no `eval` anywhere.
- **Observability.** Prometheus histograms for HTTP, retrieval and LLM latency, token counters, cache hits, abstentions, tool calls by status, injection flags; JSON logs carrying a request id that is also returned in `x-request-id`.

## Evaluation

`eval/run_all.py` uses the SQuAD v1.1 validation set as a document collection: each Wikipedia article is one document, so chunking matters, and the exact character position of every answer tells which chunk a retriever must find. Four articles are kept out of the index; their questions test abstention.

1. **Retrieval:** Recall@1/5/10 and MRR@10 for BM25, dense, hybrid, each with and without the reranker, plus chunk sizes 400 / 800 / 1200, with latency.
2. **Abstention gate:** score distributions, ROC-AUC, threshold (chosen on questions that step 3 does not use).
3. **Answers** with the local LLM: v1-style dense RAG vs v2 (hybrid + reranker + gate) vs the agent: accuracy, token F1, citation accuracy, abstention when it should and should not, latency p50 / p95, tokens and tool calls per question.
4. **Load test** against the running server: requests/s and p50 / p95 / p99 latency at concurrency 1, 8, 32, with and without reranking, and for cached answers.

## Layout

```
app/main.py              app factory, lifespan, middleware (request id, timing, metrics, logs)
app/api/                 routes, request schemas, auth + rate limit dependency
app/ingest/              loaders (PDF / DOCX / TXT), chunker with character offsets
app/retrieval/           BM25, embedders / rerankers, copy-on-write hybrid index
app/llm/client.py        async OpenAI-compatible client: retries, streaming, tool calls
app/rag.py               grounded answers, abstention, citation checking
app/agent/               tools with JSON schemas, tool-calling loop
app/core/                cache, rate limiter, prompt-injection guard, JSON logging, metrics
eval/                    data, metrics, evaluation + load test, report
tests/                   unit, API and concurrency tests (no model or network needed) + an offline fake LLM server
.github/workflows/ci.yml tests + offline evaluation smoke run
Dockerfile, docker-compose.yml, ops/prometheus.yml
```

## Limits

Exact NumPy search and a pure-Python BM25 are fine for thousands to tens of thousands of chunks; beyond that the index would move to a vector database (Qdrant / pgvector) and a BM25 engine. The answer cache and rate limiter are per process; with several workers they would move to Redis.
