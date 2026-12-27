"""A tiny OpenAI-compatible server for offline end-to-end runs (no model): picks the context sentence with the
largest word overlap with the question and cites it; with tools, it first calls search_documents.

    uvicorn tests.fake_llm_server:app --port 9999   then   LLM_BASE_URL=http://127.0.0.1:9999/v1"""
import json
import re

from fastapi import FastAPI

app = FastAPI()
W = re.compile(r"[a-z0-9]+")


def overlap(a, b):
    return len(set(W.findall(a.lower())) & set(W.findall(b.lower())))


def best_sentence(question, text):
    sents = re.split(r"(?<=[.!?])\s+", text)
    return max(sents, key=lambda s: overlap(question, s)) if sents else ""


@app.get("/v1/models")
def models():
    return {"data": [{"id": "fake"}]}


@app.post("/v1/chat/completions")
def chat(body: dict):
    msgs = body["messages"]
    user = next(m["content"] for m in msgs if m["role"] == "user")
    usage = {"prompt_tokens": sum(len(str(m.get("content", ""))) // 4 for m in msgs), "completion_tokens": 20}
    if body.get("tools"):
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        if not tool_msgs:
            call = {"id": "c1", "type": "function", "function": {"name": "search_documents", "arguments": json.dumps({"query": user})}}
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}}], "usage": usage}
        results = json.loads(tool_msgs[-1]["content"])
        if not results:
            content = "I don't know based on the provided documents."
        else:
            top = max(results, key=lambda r: overlap(user, r["text"]))
            content = f"{best_sentence(user, top['text'])} [{top['chunk_id']}]"
        return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": usage}
    q = user.rsplit("Question:", 1)[-1]
    passages = re.findall(r"\[(\d+)\] \(source: [^)]*\)\n(.*?)(?=\n\n\[\d+\] \(source|\n\nQuestion:)", user, re.S)
    if not passages:
        return {"choices": [{"message": {"role": "assistant", "content": "I don't know based on the provided documents."}}], "usage": usage}
    n, text = max(passages, key=lambda p: overlap(q, p[1]))
    return {"choices": [{"message": {"role": "assistant", "content": f"{best_sentence(q, text)} [{n}]"}}], "usage": usage}
