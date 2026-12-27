"""FastAPI service: uvicorn app.main:app --port 8000   (docs at /docs, metrics at /metrics)."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.agent.tools import build_tools
from app.api.routes import router
from app.config import Settings, get_settings
from app.core import metrics
from app.core.cache import TTLCache
from app.core.logging import request_id, setup_logging
from app.core.ratelimit import RateLimiter
from app.llm.client import LLM, OpenAICompatibleLLM
from app.rag import RAGPipeline
from app.retrieval.embedder import make_embedder, make_reranker
from app.retrieval.index import DocumentIndex

log = logging.getLogger("app")


@dataclass
class Services:
    settings: Settings
    index: DocumentIndex
    llm: LLM
    pipeline: RAGPipeline
    tools: dict
    cache: TTLCache
    limiter: RateLimiter


def build_services(settings: Settings, index: DocumentIndex | None = None, llm: LLM | None = None) -> Services:
    if index is None:
        dev = settings.embedding_device or None
        index = DocumentIndex(make_embedder(settings.embedding_backend, settings.embedding_model, dev),
                              make_reranker(settings.embedding_backend, settings.reranker_model, dev) if settings.use_reranker else None,
                              settings.chunk_size, settings.chunk_overlap, settings.rrf_k)
        if index.load(settings.index_dir):
            log.info("index loaded: %d chunks", index.size)
    llm = llm or OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.llm_timeout_s,
                                     settings.llm_max_retries, settings.llm_max_tokens, settings.llm_temperature,
                                     reasoning_effort=settings.llm_reasoning_effort)
    pipeline = RAGPipeline(index, llm, settings.top_k, settings.retrieval_mode, settings.candidate_k,
                           rerank=settings.use_reranker, min_rerank_score=settings.min_rerank_score)
    tools = build_tools(index, lambda q, k, d: pipeline.retrieve(q, k, d)[0])
    return Services(settings, index, llm, pipeline, tools, TTLCache(settings.answer_cache_size, settings.answer_cache_ttl_s),
                    RateLimiter(settings.rate_limit_per_minute))


def create_app(settings: Settings | None = None, index: DocumentIndex | None = None, llm: LLM | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.svc = build_services(settings, index, llm)
        log.info("ready: model=%s retrieval=%s rerank=%s", settings.llm_model, settings.retrieval_mode, settings.use_reranker)
        yield
        close = getattr(app.state.svc.llm, "aclose", None)
        if close:
            await close()

    app = FastAPI(title="RAG Assistant", version="2.0.0", lifespan=lifespan,
                  description="Grounded question answering and a tool-calling agent over your documents.")

    @app.middleware("http")
    async def observe(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            log.exception("unhandled error")
            response = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        finally:
            dt = time.perf_counter() - t0
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            metrics.HTTP_LATENCY.labels(route=path, method=request.method, status=str(status)).observe(dt)
            if path not in ("/metrics", "/health"):
                log.info("request", extra={"route": path, "status": status, "duration_ms": round(dt * 1000, 1)})
            request_id.reset(token)
        response.headers["x-request-id"] = rid
        return response

    app.include_router(router)
    return app


setup_logging()
app = create_app()
