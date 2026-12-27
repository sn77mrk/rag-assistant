"""Prometheus metrics (scraped from GET /metrics)."""
from prometheus_client import Counter, Histogram

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)

HTTP_LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["route", "method", "status"], buckets=BUCKETS)
RETRIEVAL_LATENCY = Histogram("retrieval_duration_seconds", "Retrieval latency", ["mode", "rerank"], buckets=BUCKETS)
LLM_LATENCY = Histogram("llm_request_duration_seconds", "LLM call latency", buckets=BUCKETS)
LLM_TOKENS = Counter("llm_tokens_total", "LLM tokens", ["kind"])
LLM_RETRIES = Counter("llm_retries_total", "LLM call retries")
LLM_ERRORS = Counter("llm_errors_total", "LLM call failures after retries", ["kind"])
CACHE = Counter("answer_cache_total", "Answer cache lookups", ["result"])
ABSTAINED = Counter("answers_abstained_total", "Questions answered with 'not in the documents'")
AGENT_STEPS = Histogram("agent_steps", "Tool-calling steps per agent run", buckets=(1, 2, 3, 4, 5, 6, 8, 10))
TOOL_CALLS = Counter("agent_tool_calls_total", "Agent tool calls", ["tool", "status"])
INJECTION = Counter("prompt_injection_flags_total", "Inputs or retrieved chunks flagged as possible prompt injection", ["where"])
