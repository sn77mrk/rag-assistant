from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.agent.loop import Agent
from app.core import metrics
from app.core.guard import looks_like_injection
from app.ingest.loaders import UnsupportedFileType, load_bytes
from app.llm.client import LLMError

from .schemas import AgentRequest, AskRequest, SearchRequest

log = logging.getLogger(__name__)
router = APIRouter()
_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


def state(request: Request):
    return request.app.state.svc


def guard(request: Request):
    """API-key auth (when keys are configured) + per-key rate limit."""
    svc = request.app.state.svc
    key = request.headers.get("x-api-key", "")
    if svc.settings.api_key_set and key not in svc.settings.api_key_set:
        raise HTTPException(401, "missing or invalid X-API-Key")
    ok, retry = svc.limiter.allow(key or (request.client.host if request.client else "anon"))
    if not ok:
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(int(retry) + 1)})


@router.get("/health", tags=["ops"])
def health():
    return {"status": "ok"}


@router.get("/ready", tags=["ops"])
def ready(svc=Depends(state)):
    return {"status": "ready", "documents": len(svc.index.docs), "chunks": svc.index.size, "llm_model": svc.llm.model}


@router.get("/metrics", tags=["ops"])
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.post("/v1/documents", tags=["documents"], dependencies=[Depends(guard)], status_code=201)
async def upload(file: UploadFile = File(...), svc=Depends(state)):
    data = await file.read()
    if len(data) > svc.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file larger than {svc.settings.max_upload_mb} MB")
    try:
        text = await asyncio.to_thread(load_bytes, file.filename or "upload.txt", data)
    except UnsupportedFileType as e:
        raise HTTPException(415, str(e))
    if not text:
        raise HTTPException(422, "no text could be extracted")
    doc_id = _SAFE_ID.sub("_", file.filename or "upload")
    n = await asyncio.to_thread(svc.index.add_document, doc_id, text, {"filename": file.filename})
    svc.cache.clear()  # answers may change with new documents
    await asyncio.to_thread(svc.index.save, svc.settings.index_dir)
    return {"doc_id": doc_id, "chunks": n, "flagged_injection": looks_like_injection(text)}


@router.get("/v1/documents", tags=["documents"], dependencies=[Depends(guard)])
def list_docs(svc=Depends(state)):
    return svc.index.list_documents()


@router.delete("/v1/documents/{doc_id}", tags=["documents"], dependencies=[Depends(guard)])
async def delete_doc(doc_id: str, svc=Depends(state)):
    if not await asyncio.to_thread(svc.index.delete_document, doc_id):
        raise HTTPException(404, "document not found")
    svc.cache.clear()
    await asyncio.to_thread(svc.index.save, svc.settings.index_dir)
    return {"deleted": doc_id}


@router.post("/v1/search", tags=["qa"], dependencies=[Depends(guard)])
async def search(req: SearchRequest, svc=Depends(state)):
    hits = await asyncio.to_thread(svc.index.search, req.query, req.k, req.mode, svc.settings.candidate_k,
                                   req.rerank, req.doc_ids)
    return {"hits": [h.to_dict() for h in hits]}


def _cache_key(req: AskRequest, svc) -> str:
    raw = json.dumps([req.question.strip().lower(), sorted(req.doc_ids or []), svc.llm.model, svc.index.size])
    return hashlib.sha256(raw.encode()).hexdigest()


@router.post("/v1/ask", tags=["qa"], dependencies=[Depends(guard)])
async def ask(req: AskRequest, svc=Depends(state)):
    if looks_like_injection(req.question):
        metrics.INJECTION.labels(where="question").inc()
    key = _cache_key(req, svc)
    cached = svc.cache.get(key)
    if cached is not None and not req.include_context:
        metrics.CACHE.labels(result="hit").inc()
        return {**cached, "cached": True}
    metrics.CACHE.labels(result="miss").inc()
    try:
        ans = await svc.pipeline.answer(req.question, req.doc_ids)
    except LLMError as e:
        log.error("llm failure: %s", e)
        raise HTTPException(503, "language model unavailable, try again later")
    out = ans.to_dict(with_context=req.include_context)
    svc.cache.set(key, ans.to_dict())
    return {**out, "cached": False}


@router.post("/v1/ask/stream", tags=["qa"], dependencies=[Depends(guard)])
async def ask_stream(req: AskRequest, svc=Depends(state)):
    async def events():
        try:
            async for kind, payload in svc.pipeline.stream(req.question):
                if kind == "context":
                    yield f"event: context\ndata: {json.dumps([h.chunk.chunk_id for h in payload])}\n\n"
                else:
                    yield f"data: {json.dumps(payload)}\n\n"
            yield "event: done\ndata: {}\n\n"
        except LLMError:
            yield "event: error\ndata: \"language model unavailable\"\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/v1/agent", tags=["qa"], dependencies=[Depends(guard)])
async def agent(req: AgentRequest, svc=Depends(state)):
    try:
        res = await Agent(svc.llm, svc.tools, max_steps=req.max_steps).run(req.question)
    except LLMError as e:
        log.error("llm failure: %s", e)
        raise HTTPException(503, "language model unavailable, try again later")
    return res.to_dict()
