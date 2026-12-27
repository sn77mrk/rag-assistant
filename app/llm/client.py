"""Async client for any OpenAI-compatible chat API (Ollama, vLLM, Groq, OpenAI).

Production concerns handled here: connection pooling (one httpx.AsyncClient), timeouts, retries with exponential
backoff + jitter on 429 / 5xx / network errors, token-usage accounting, streaming (SSE) and tool calls."""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol

import httpx

from app.core import metrics

log = logging.getLogger(__name__)
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    message: dict = field(default_factory=dict)  # assistant message to append to the conversation


class LLM(Protocol):
    model: str

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, **kw) -> ChatResult: ...

    def stream(self, messages: list[dict], **kw) -> AsyncIterator[str]: ...


class LLMError(RuntimeError):
    pass


def parse_tool_calls(message: dict) -> list[ToolCall]:
    calls = []
    for i, tc in enumerate(message.get("tool_calls") or []):
        fn = tc.get("function", {})
        raw = fn.get("arguments", "{}")
        args, err = {}, None
        if isinstance(raw, dict):
            args = raw
        else:
            try:
                args = json.loads(raw or "{}")
                if not isinstance(args, dict):
                    args, err = {}, "arguments are not a JSON object"
            except json.JSONDecodeError as e:
                err = f"invalid JSON arguments: {e.msg}"
        calls.append(ToolCall(tc.get("id") or f"call_{i}", fn.get("name", ""), args,
                              raw if isinstance(raw, str) else json.dumps(raw), err))
    return calls


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 120.0, max_retries: int = 3,
                 max_tokens: int = 512, temperature: float = 0.0, transport: httpx.AsyncBaseTransport | None = None,
                 reasoning_effort: str = ""):
        self.model, self.max_retries = model, max_retries
        self.defaults = {"max_tokens": max_tokens, "temperature": temperature}
        if reasoning_effort:
            self.defaults["reasoning_effort"] = reasoning_effort
        self.http = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=httpx.Timeout(timeout_s, connect=10.0),
                                      headers={"Authorization": f"Bearer {api_key}"}, transport=transport,
                                      limits=httpx.Limits(max_connections=64, max_keepalive_connections=16))

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _post(self, payload: dict) -> dict:
        delay = 0.5
        for attempt in range(self.max_retries + 1):
            try:
                r = await self.http.post("/chat/completions", json=payload)
                if r.status_code in RETRY_STATUS and attempt < self.max_retries:
                    raise httpx.HTTPStatusError(f"retryable {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                return r.json()
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if (status is not None and status not in RETRY_STATUS) or attempt >= self.max_retries:
                    metrics.LLM_ERRORS.labels(kind=str(status or type(e).__name__)).inc()
                    raise LLMError(f"LLM request failed after {attempt + 1} attempt(s): {e}") from e
                metrics.LLM_RETRIES.inc()
                sleep = delay * (2 ** attempt) * (0.5 + random.random())
                log.warning("LLM call failed (%s), retry %d in %.2fs", status or type(e).__name__, attempt + 1, sleep)
                await asyncio.sleep(sleep)
        raise LLMError("unreachable")

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, **kw) -> ChatResult:
        payload = {"model": self.model, "messages": messages, **self.defaults, **kw}
        if tools:
            payload["tools"] = tools
        t0 = time.perf_counter()
        data = await self._post(payload)
        dt = time.perf_counter() - t0
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        res = ChatResult(content=msg.get("content") or "", tool_calls=parse_tool_calls(msg),
                         prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0),
                         latency_s=dt, message={k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        metrics.LLM_LATENCY.observe(dt)
        metrics.LLM_TOKENS.labels(kind="prompt").inc(res.prompt_tokens)
        metrics.LLM_TOKENS.labels(kind="completion").inc(res.completion_tokens)
        return res

    async def stream(self, messages: list[dict], **kw) -> AsyncIterator[str]:
        payload = {"model": self.model, "messages": messages, "stream": True, **self.defaults, **kw}
        async with self.http.stream("POST", "/chat/completions", json=payload) as r:
            if r.status_code >= 400:
                await r.aread()
                raise LLMError(f"LLM stream failed: {r.status_code} {r.text[:200]}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if delta:
                    yield delta


class ScriptedLLM:
    """Test double: returns queued responses (str = text, dict = raw assistant message with tool_calls)."""

    def __init__(self, responses: list, model: str = "scripted"):
        self.model, self.responses, self.calls = model, list(responses), []

    async def chat(self, messages, tools=None, **kw) -> ChatResult:
        self.calls.append({"messages": messages, "tools": tools})
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if callable(r):
            r = r(messages)
        msg = {"role": "assistant", "content": r} if isinstance(r, str) else {"role": "assistant", **r}
        return ChatResult(content=msg.get("content") or "", tool_calls=parse_tool_calls(msg), prompt_tokens=10,
                          completion_tokens=5, message=msg)

    async def stream(self, messages, **kw):
        res = await self.chat(messages)
        for word in res.content.split(" "):
            yield word + " "
