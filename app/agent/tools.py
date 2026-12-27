"""Tools the agent can call. Each tool has a JSON schema (OpenAI function-calling format) and validated arguments."""
from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from typing import Any, Callable

from app.core.guard import looks_like_injection
from app.retrieval.index import DocumentIndex


class ToolError(ValueError):
    pass


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}

    def __call__(self, args: dict) -> Any:
        props, required = self.parameters.get("properties", {}), self.parameters.get("required", [])
        missing = [r for r in required if r not in args]
        if missing:
            raise ToolError(f"missing required argument(s): {missing}")
        unknown = [a for a in args if a not in props]
        if unknown:
            raise ToolError(f"unknown argument(s): {unknown}")
        for k, v in args.items():
            t = props[k].get("type")
            ok = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
                  "array": isinstance(v, list)}.get(t, True)
            if not ok:
                raise ToolError(f"argument {k!r} must be of type {t}")
        return self.fn(**args)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def safe_eval(expr: str) -> float:
    """Arithmetic only - no names, calls or attributes (never eval())."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ToolError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ToolError(f"unsupported expression element: {type(node).__name__}")
    if len(expr) > 200:
        raise ToolError("expression too long")
    try:
        return ev(ast.parse(expr, mode="eval"))
    except SyntaxError as e:
        raise ToolError(f"invalid expression: {e.msg}") from e
    except ZeroDivisionError as e:
        raise ToolError("division by zero") from e


def build_tools(index: DocumentIndex, search_fn: Callable[[str, int, list[str] | None], list]) -> dict[str, Tool]:
    def search_documents(query: str, k: int = 5, doc_id: str | None = None):
        if not query.strip():
            raise ToolError("query must not be empty")
        hits = search_fn(query, max(1, min(int(k), 10)), [doc_id] if doc_id else None)
        return [{"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id, "text": h.chunk.text[:600],
                 **({"relevance": round(h.rerank_score, 2)} if h.rerank_score is not None else {})}
                for h in hits if not looks_like_injection(h.chunk.text)]

    def read_chunk(chunk_id: str):
        if "#" not in chunk_id:
            raise ToolError("chunk_id looks like '<doc_id>#<index>'")
        doc_id, _, idx = chunk_id.rpartition("#")
        if not idx.isdigit():
            raise ToolError("chunk index must be a number")
        c = index.get_chunk(doc_id, int(idx))
        if c is None:
            raise ToolError(f"no chunk {chunk_id}")
        nxt = index.get_chunk(doc_id, int(idx) + 1)
        return {"chunk_id": chunk_id, "text": c.text, "next_chunk_id": nxt.chunk_id if nxt else None}

    def list_documents():
        return [{"doc_id": d["doc_id"], "n_chunks": d["n_chunks"]} for d in index.list_documents()][:200]

    def calculator(expression: str):
        return {"expression": expression, "result": safe_eval(expression)}

    tools = [
        Tool("search_documents", "Search the document collection. Returns the most relevant passages with chunk ids "
             "and a relevance score (higher is better; below about 0 the passage is usually unrelated).",
             {"type": "object", "properties": {"query": {"type": "string", "description": "search query"},
                                               "k": {"type": "integer", "description": "number of passages (1-10)"},
                                               "doc_id": {"type": "string", "description": "optional: only this document"}},
              "required": ["query"]}, search_documents),
        Tool("read_chunk", "Read one passage in full by chunk id (also returns the id of the next passage).",
             {"type": "object", "properties": {"chunk_id": {"type": "string"}}, "required": ["chunk_id"]}, read_chunk),
        Tool("list_documents", "List the documents in the collection.",
             {"type": "object", "properties": {}}, list_documents),
        Tool("calculator", "Evaluate an arithmetic expression, e.g. '(120 - 15) * 0.2'.",
             {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}, calculator),
    ]
    return {t.name: t for t in tools}


def tool_result_json(value: Any, limit: int = 4000) -> str:
    s = json.dumps(value, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + '..."(truncated)"'
