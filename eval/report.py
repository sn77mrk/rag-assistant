"""results/*.json -> results/REPORT.md + charts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def _style(ax, title):
    ax.set_facecolor(SURF)
    ax.figure.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=10, fontweight="bold")


def _load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def write_report() -> None:
    summary, retrieval, gate = _load("summary.json") or {}, _load("retrieval.json") or [], _load("gate.json")
    answers, load = _load("answers.json") or [], _load("load.json") or []
    L = ["# RAG Assistant v2 - evaluation report", "",
         f"Dataset: {summary.get('dataset')} - {summary.get('documents')} documents indexed, "
         f"{summary.get('questions_answerable')} answerable questions, {summary.get('questions_unanswerable')} questions about "
         "articles that are NOT indexed (the right answer is to abstain).",
         f"Models: embeddings `{summary.get('embedding_model')}`, reranker `{summary.get('reranker_model')}`, "
         f"LLM `{summary.get('llm_model')}` (backend: {summary.get('embedding_backend')}).", ""]

    if retrieval:
        main = [r for r in retrieval if r["chunk_size"] == 800]
        L += ["## Retrieval (gold = the chunk that contains the answer position)", "",
              "| retriever | reranker | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 ms | p95 ms |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        L += [f"| {r['mode']} | {'yes' if r['rerank'] else 'no'} | {r['recall@1']:.3f} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | "
              f"{r['mrr@10']:.3f} | {r['latency_ms_p50']:.1f} | {r['latency_ms_p95']:.1f} |" for r in main]
        sizes = [r for r in retrieval if r["mode"] == "hybrid" and r["rerank"]]
        if len(sizes) > 1:
            L += ["", "Chunk size (hybrid + reranker):", "", "| chunk size | chunks | Recall@1 | Recall@5 | MRR@10 | index build s |",
                  "|---:|---:|---:|---:|---:|---:|"]
            L += [f"| {r['chunk_size']} | {r['n_chunks']:,} | {r['recall@1']:.3f} | {r['recall@5']:.3f} | {r['mrr@10']:.3f} | "
                  f"{r['index_seconds']} |" for r in sorted(sizes, key=lambda r: r["chunk_size"])]
        fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
        labels = [f"{r['mode']}{' + rerank' if r['rerank'] else ''}" for r in main]
        x = range(len(main))
        ax.bar([i - 0.2 for i in x], [r["recall@1"] for r in main], 0.4, color=BLUE, label="Recall@1")
        ax.bar([i + 0.2 for i in x], [r["recall@5"] for r in main], 0.4, color=AQUA, label="Recall@5")
        ax.set_xticks(list(x), labels)
        ax.set_ylim(0, 1)
        _style(ax, "Retrieval quality by configuration (chunk size 800)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(RES / "retrieval.png")
        plt.close(fig)
        L += ["", "![retrieval](retrieval.png)", ""]

    if gate:
        L += ["## Abstention gate", "",
              f"The top reranker score separates answerable from not-in-the-documents questions with ROC-AUC {gate['auc']:.3f}. "
              f"Chosen on {gate['n_pos']} + {gate['n_neg']} questions that the answer evaluation does not use. "
              f"Threshold {gate['threshold']:.2f} (max balanced accuracy) keeps {gate['kept_answerable']:.1%} of answerable "
              f"questions and rejects {gate['rejected_unanswerable']:.1%} of unanswerable ones before any LLM call.", ""]
        fig, ax = plt.subplots(figsize=(7, 2.8), dpi=150)
        ax.hist(gate["pos_scores"], bins=40, alpha=0.75, color=BLUE, label="answerable")
        ax.hist(gate["neg_scores"], bins=40, alpha=0.75, color=ORANGE, label="not in the documents")
        ax.axvline(gate["threshold"], color=INK, linewidth=1, linestyle="--")
        _style(ax, "Top reranker score per question")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(RES / "gate.png")
        plt.close(fig)
        L += ["![gate](gate.png)", ""]

    if answers:
        L += ["## Answers", "",
              "Accuracy = a gold answer appears in the generated answer (answerable questions). Citation accuracy = a cited "
              "chunk contains the gold answer position.", "",
              "| system | n | accuracy | token F1 | citation acc. | abstains when it should | abstains when it should not | "
              "p50 s | p95 s | tokens / q | tool calls / q |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        L += [f"| {a['system']} | {a['n_answerable']}+{a['n_unanswerable']} | {a['accuracy']:.3f} | {a['token_f1']:.3f} | "
              f"{a['citation_accuracy']:.3f} | {a['correct_abstention']:.3f} | {a['false_abstention']:.3f} | {a['latency_s_p50']:.2f} | "
              f"{a['latency_s_p95']:.2f} | {a['tokens_per_question']:.0f} | {a['tool_calls_per_question']:.1f} |" for a in answers]
        L += [""]

    if load:
        L += ["## Load test (single uvicorn process on this machine)", "",
              "| endpoint | reranker | concurrency | requests | req/s | p50 ms | p95 ms | p99 ms | errors |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        L += [f"| {r['path']}{' (' + r['note'] + ')' if r.get('note') else ''} | {'yes' if r.get('rerank') else '-' if 'rerank' not in r else 'no'} | "
              f"{r['concurrency']} | {r['requests']:,} | {r['rps']:.0f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['p99_ms']:.1f} | {r['errors']} |"
              for r in load]
        L += [""]
    (RES / "REPORT.md").write_text("\n".join(L))


if __name__ == "__main__":
    write_report()
