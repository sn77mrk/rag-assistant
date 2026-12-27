"""End-to-end evaluation: retrieval ablations, abstention gate, answer quality (RAG vs agent), load test.

    python -m eval.run_all                 # full run (SQuAD, sentence-transformers, Ollama)
    python -m eval.run_all --quick         # smaller samples
    python -m eval.run_all --synthetic --backend hashing --skip-llm   # offline smoke test (CI)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from app.agent.loop import Agent
from app.agent.tools import build_tools
from app.config import Settings
from app.llm.client import OpenAICompatibleLLM
from app.rag import RAGPipeline
from app.retrieval.embedder import make_embedder, make_reranker
from app.retrieval.index import DocumentIndex

from . import metrics as M
from .data import calibration_split, load_squad, sample, synthetic

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def build_index(docs: dict[str, str], backend: str, settings: Settings, chunk_size: int, embedder=None, reranker=None):
    idx = DocumentIndex(embedder or make_embedder(backend, settings.embedding_model),
                        reranker or make_reranker(backend, settings.reranker_model),
                        chunk_size=chunk_size, chunk_overlap=chunk_size // 8, rrf_k=settings.rrf_k)
    t0 = time.perf_counter()
    n = idx.add_documents([(d, t, {}) for d, t in docs.items()])
    return idx, n, time.perf_counter() - t0


def eval_retrieval(idx: DocumentIndex, qs, mode: str, rerank: bool, candidate_k: int) -> dict:
    ranks, lat = [], []
    for q in qs:
        t0 = time.perf_counter()
        hits = idx.search(q.question, k=10, mode=mode, candidate_k=candidate_k, rerank=rerank)
        lat.append((time.perf_counter() - t0) * 1000)
        ranks.append(M.gold_rank(hits, q.doc_id, q.answer_pos))
    return {"mode": mode, "rerank": rerank, "n": len(qs), "recall@1": M.recall_at(ranks, 1), "recall@5": M.recall_at(ranks, 5),
            "recall@10": M.recall_at(ranks, 10), "mrr@10": M.mrr(ranks), "latency_ms_p50": M.pct(lat, 50),
            "latency_ms_p95": M.pct(lat, 95)}


def calibrate_gate(idx: DocumentIndex, answerable, unanswerable, candidate_k: int) -> dict:
    def top(q):
        hits = idx.search(q.question, k=1, mode="hybrid", candidate_k=candidate_k, rerank=True)
        return hits[0].rerank_score if hits else -99.0
    pos, neg = [top(q) for q in answerable], [top(q) for q in unanswerable]
    best = max(sorted(set(pos + neg)), key=lambda t: np.mean(np.array(pos) >= t) + np.mean(np.array(neg) < t))
    return {"auc": M.roc_auc(pos, neg), "threshold": float(best), "kept_answerable": float(np.mean(np.array(pos) >= best)),
            "rejected_unanswerable": float(np.mean(np.array(neg) < best)), "n_pos": len(pos), "n_neg": len(neg),
            "pos_scores": pos, "neg_scores": neg}


async def eval_answers(system: str, runner, qs, idx_hits_ok) -> dict:
    rows = []
    for i, q in enumerate(qs):
        t0 = time.perf_counter()
        try:
            out = await runner(q.question)
            err = None
        except Exception as e:  # keep going; count failures
            out, err = {"answer": "", "abstained": False, "citations": []}, str(e)[:200]
        rows.append({"qid": q.qid, "answerable": q.answerable, "answer": out["answer"], "abstained": out["abstained"],
                     "correct": q.answerable and not out["abstained"] and M.contains_answer(out["answer"], q.answers),
                     "f1": M.best_f1(out["answer"], q.answers) if q.answerable else 0.0,
                     "citation_ok": idx_hits_ok(out.get("citations", []), q) if q.answerable and not out["abstained"] else None,
                     "latency_s": time.perf_counter() - t0, "tokens": out.get("tokens", 0), "tool_calls": out.get("tool_calls", 0),
                     "error": err})
        if (i + 1) % 25 == 0:
            log(f"  {system}: {i + 1}/{len(qs)}")
    a = [r for r in rows if r["answerable"]]
    u = [r for r in rows if not r["answerable"]]
    cites = [r["citation_ok"] for r in a if r["citation_ok"] is not None]
    lat = [r["latency_s"] for r in rows]
    return {"system": system, "n_answerable": len(a), "n_unanswerable": len(u),
            "accuracy": float(np.mean([r["correct"] for r in a])) if a else 0.0,
            "token_f1": float(np.mean([r["f1"] for r in a])) if a else 0.0,
            "false_abstention": float(np.mean([r["abstained"] for r in a])) if a else 0.0,
            "correct_abstention": float(np.mean([r["abstained"] for r in u])) if u else 0.0,
            "citation_accuracy": float(np.mean(cites)) if cites else 0.0,
            "latency_s_p50": M.pct(lat, 50), "latency_s_p95": M.pct(lat, 95),
            "tokens_per_question": float(np.mean([r["tokens"] for r in rows])) if rows else 0.0,
            "tool_calls_per_question": float(np.mean([r["tool_calls"] for r in rows])) if rows else 0.0,
            "errors": sum(r["error"] is not None for r in rows), "rows": rows}


async def load_test(base: str, path: str, payloads: list[dict], concurrency: int, seconds: float, headers=None) -> dict:
    lat, errors, stop = [], 0, time.perf_counter() + seconds
    async with httpx.AsyncClient(base_url=base, timeout=60, headers=headers,
                                 limits=httpx.Limits(max_connections=concurrency * 2)) as c:
        async def worker(w):
            nonlocal errors
            i = w
            while time.perf_counter() < stop:
                t0 = time.perf_counter()
                try:
                    r = await c.post(path, json=payloads[i % len(payloads)])
                    if r.status_code != 200:
                        errors += 1
                except httpx.HTTPError:
                    errors += 1
                lat.append((time.perf_counter() - t0) * 1000)
                i += concurrency
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(w) for w in range(concurrency)))
        wall = time.perf_counter() - t0
    return {"path": path, "concurrency": concurrency, "requests": len(lat), "rps": len(lat) / wall, "errors": errors,
            "p50_ms": M.pct(lat, 50), "p95_ms": M.pct(lat, 95), "p99_ms": M.pct(lat, 99)}


def llm_available(settings: Settings) -> bool:
    try:
        return httpx.get(settings.llm_base_url.rstrip("/") + "/models", timeout=5,
                         headers={"Authorization": f"Bearer {settings.llm_api_key}"}).status_code == 200
    except httpx.HTTPError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="offline synthetic dataset instead of SQuAD")
    ap.add_argument("--backend", default=os.getenv("EMBEDDING_BACKEND", "sentence-transformers"))
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--skip-load", action="store_true")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    settings = Settings(embedding_backend=args.backend)
    n_ret = 200 if args.quick else 1000
    n_ans, n_unans = (30, 10) if args.quick else (150, 50)
    n_ag, n_ag_u = (10, 5) if args.quick else (60, 20)
    sizes = [800] if args.quick else [400, 800, 1200]
    random.seed(0)

    log("loading data")
    docs, qs = synthetic() if args.synthetic else load_squad()
    answerable = [q for q in qs if q.answerable]
    ret_qs = random.Random(1).sample(answerable, min(n_ret, len(answerable)))
    summary = {"dataset": "synthetic" if args.synthetic else "SQuAD v1.1 validation", "documents": len(docs),
               "questions_answerable": len(answerable), "questions_unanswerable": len(qs) - len(answerable),
               "embedding_backend": args.backend, "embedding_model": settings.embedding_model,
               "reranker_model": settings.reranker_model, "llm_model": settings.llm_model}

    # ---------------------------------------------------------------- retrieval ablations
    embedder = make_embedder(args.backend, settings.embedding_model)
    reranker = make_reranker(args.backend, settings.reranker_model)
    retrieval, main_idx = [], None
    for size in sizes:
        log(f"indexing with chunk_size={size}")
        idx, n_chunks, secs = build_index(docs, args.backend, settings, size, embedder, reranker)
        configs = ([("bm25", False), ("dense", False), ("hybrid", False), ("dense", True), ("hybrid", True)]
                   if size == 800 else [("hybrid", True)])
        for mode, rr in configs:
            r = eval_retrieval(idx, ret_qs, mode, rr, settings.candidate_k)
            r.update(chunk_size=size, n_chunks=n_chunks, index_seconds=round(secs, 1))
            retrieval.append(r)
            log(f"  {mode:6s} rerank={rr!s:5s} R@5={r['recall@5']:.3f} MRR={r['mrr@10']:.3f} p50={r['latency_ms_p50']:.1f}ms")
        if size == 800:
            main_idx = idx
    (RES / "retrieval.json").write_text(json.dumps(retrieval, indent=2))

    log("calibrating the abstention gate")
    # the answer evaluation below uses this threshold, so its questions must not help to choose it
    eval_qs, agent_qs = sample(qs, n_ans, n_unans, seed=3), sample(qs, n_ag, n_ag_u, seed=4)
    pos, neg = calibration_split(qs, eval_qs + agent_qs)
    rng = random.Random(2)
    gate = calibrate_gate(main_idx, rng.sample(pos, min(300, len(pos))), rng.sample(neg, min(300, len(neg))),
                          settings.candidate_k)
    (RES / "gate.json").write_text(json.dumps(gate))
    log(f"  gate AUC={gate['auc']:.3f} threshold={gate['threshold']:.2f}")
    main_idx.save(ROOT / "index")

    # ---------------------------------------------------------------- answers (needs the LLM)
    answers = []
    if not args.skip_llm and llm_available(settings):
        llm = OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.llm_timeout_s,
                                  settings.llm_max_retries, settings.llm_max_tokens, 0.0,
                                  reasoning_effort=settings.llm_reasoning_effort)

        def cite_ok(cites, q):
            for cid in cites:
                d, _, i = cid.rpartition("#")
                c = main_idx.get_chunk(d, int(i)) if i.isdigit() else None
                if c and c.doc_id == q.doc_id and c.start <= q.answer_pos < c.end:
                    return True
            return False

        def rag_runner(pipe):
            async def run(question):
                a = await pipe.answer(question)
                return {"answer": a.answer, "abstained": a.abstained, "citations": a.citations,
                        "tokens": a.prompt_tokens + a.completion_tokens}
            return run

        baseline = RAGPipeline(main_idx, llm, top_k=5, mode="dense", rerank=False, min_rerank_score=None)
        v2 = RAGPipeline(main_idx, llm, top_k=5, mode="hybrid", candidate_k=settings.candidate_k, rerank=True,
                         min_rerank_score=gate["threshold"])
        tools = build_tools(main_idx, lambda q, k, d: v2.retrieve(q, k, d)[0])
        agent = Agent(llm, tools, max_steps=6)

        async def agent_run(question):
            r = await agent.run(question)
            abst = "don't know" in r.answer.lower() or r.stop_reason != "answer"
            return {"answer": r.answer, "abstained": abst, "citations": r.citations,
                    "tokens": r.prompt_tokens + r.completion_tokens, "tool_calls": r.n_tool_calls}

        async def run_all():
            out = []
            for name, runner, qset in (("dense RAG, no reranker, no gate (v1-style)", rag_runner(baseline), eval_qs),
                                       ("hybrid + reranker + abstention gate (v2)", rag_runner(v2), eval_qs),
                                       ("tool-calling agent (v2)", agent_run, agent_qs)):
                log(f"answer eval: {name} on {len(qset)} questions")
                out.append(await eval_answers(name, runner, qset, cite_ok))
            await llm.aclose()
            return out
        answers = asyncio.run(run_all())
        for a in answers:
            log(f"  {a['system']}: acc={a['accuracy']:.3f} abstain(unans)={a['correct_abstention']:.3f} "
                f"p50={a['latency_s_p50']:.2f}s")
        (RES / "answers.json").write_text(json.dumps(answers, indent=1))
    else:
        log("skipping answer evaluation (no LLM reachable or --skip-llm)")

    # ---------------------------------------------------------------- load test against the real server
    load = []
    if not args.skip_load:
        port = 8765
        env = {**os.environ, "EMBEDDING_BACKEND": args.backend, "INDEX_DIR": str(ROOT / "index"), "EMBEDDING_DEVICE": "cpu",
               "MIN_RERANK_SCORE": str(gate["threshold"]), "RATE_LIMIT_PER_MINUTE": "0", "API_KEYS": ""}
        log("load test: starting the API server")
        srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port), "--log-level", "warning"],
                               cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(240):
                try:
                    if httpx.get(base + "/ready", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            secs = 5 if args.quick else 15
            payload_qs = [{"query": q.question, "k": 5} for q in ret_qs[:200]]
            for rr in (False, True):
                for conc in (1, 8, 32):
                    r = asyncio.run(load_test(base, "/v1/search", [{**p, "rerank": rr} for p in payload_qs], conc, secs))
                    r["rerank"] = rr
                    load.append(r)
                    log(f"  /v1/search rerank={rr} c={conc}: {r['rps']:.0f} rps p95={r['p95_ms']:.1f}ms errors={r['errors']}")
            if answers:  # cached answers: warm one question, then hammer it
                q = {"question": eval_qs[0].question}
                httpx.post(base + "/v1/ask", json=q, timeout=300)
                r = asyncio.run(load_test(base, "/v1/ask", [q], 32, secs))
                r["note"] = "answer cache hits"
                load.append(r)
                log(f"  /v1/ask cached c=32: {r['rps']:.0f} rps p95={r['p95_ms']:.1f}ms")
        finally:
            srv.terminate()
            srv.wait(timeout=20)
        (RES / "load.json").write_text(json.dumps(load, indent=2))

    summary.update(gate={k: v for k, v in gate.items() if not k.endswith("_scores")})
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    from .report import write_report
    write_report()
    log("done: results/REPORT.md")


if __name__ == "__main__":
    main()
