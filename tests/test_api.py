import json

from fastapi.testclient import TestClient

from app.llm.client import ScriptedLLM
from app.main import create_app


def client(settings, index=None, llm=None):
    return TestClient(create_app(settings, index=index, llm=llm or ScriptedLLM(["Answer [1]."])))


def test_upload_search_ask_cache_delete(settings):
    llm = ScriptedLLM(["Within 30 days [1]."])
    with client(settings, llm=llm) as c:
        r = c.post("/v1/documents", files={"file": ("refunds.txt", b"Refund policy. Return items within 30 days for a refund.")})
        assert r.status_code == 201 and r.json()["chunks"] == 1
        assert c.get("/v1/documents").json()[0]["doc_id"] == "refunds.txt"
        hits = c.post("/v1/search", json={"query": "return refund days", "mode": "bm25"}).json()["hits"]
        assert hits[0]["doc_id"] == "refunds.txt"
        a1 = c.post("/v1/ask", json={"question": "How long can I return items?"}).json()
        a2 = c.post("/v1/ask", json={"question": "how long can i return items? "}).json()
        assert a1["citations"] == ["refunds.txt#0"] and not a1["cached"] and a2["cached"] and len(llm.calls) == 1
        assert c.delete("/v1/documents/refunds.txt").status_code == 200
        assert c.delete("/v1/documents/refunds.txt").status_code == 404
        assert c.get("/ready").json()["chunks"] == 0


def test_validation_and_unsupported_files(settings):
    with client(settings) as c:
        assert c.post("/v1/ask", json={"question": ""}).status_code == 422
        assert c.post("/v1/search", json={"query": "x", "mode": "magic"}).status_code == 422
        assert c.post("/v1/documents", files={"file": ("x.exe", b"MZ")}).status_code == 415


def test_auth_and_rate_limit(settings):
    s = settings.model_copy(update={"api_keys": "secret", "rate_limit_per_minute": 2})
    with client(s) as c:
        assert c.get("/v1/documents").status_code == 401
        h = {"X-API-Key": "secret"}
        assert [c.get("/v1/documents", headers=h).status_code for _ in range(3)] == [200, 200, 429]
        assert c.get("/health").status_code == 200  # ops endpoints stay open


def test_stream_agent_metrics_and_request_id(settings, index):
    llm = ScriptedLLM([{"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
        "name": "search_documents", "arguments": json.dumps({"query": "warranty water damage"})}}]},
        "Water damage is not covered [warranty.txt#0]."])
    with client(settings, index=index, llm=llm) as c:
        r = c.post("/v1/agent", json={"question": "Is water damage covered?"})
        body = r.json()
        assert r.status_code == 200 and body["citations"] == ["warranty.txt#0"] and body["n_tool_calls"] == 1
        assert len(r.headers["x-request-id"]) == 12
        s = c.post("/v1/ask/stream", json={"question": "warranty years"})
        assert "event: context" in s.text and "event: done" in s.text
        m = c.get("/metrics").text
        assert "agent_tool_calls_total" in m and "http_request_duration_seconds" in m


def test_llm_outage_returns_503(settings, index):
    class Down(ScriptedLLM):
        async def chat(self, *a, **k):
            from app.llm.client import LLMError
            raise LLMError("down")
    with client(settings, index=index, llm=Down(["x"])) as c:
        r = c.post("/v1/ask", json={"question": "refund days"})
        assert r.status_code == 503
