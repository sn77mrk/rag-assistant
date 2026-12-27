"""Retrieval and answer metrics (SQuAD-style normalisation for answers)."""
from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def contains_answer(pred: str, golds: list[str]) -> bool:
    p = f" {normalize(pred)} "
    return any(f" {normalize(g)} " in p for g in golds if normalize(g))


def best_f1(pred: str, golds: list[str]) -> float:
    return max((token_f1(pred, g) for g in golds), default=0.0)


def gold_rank(hits, doc_id: str, pos: int) -> int | None:
    """1-based rank of the first retrieved chunk that contains the gold answer position."""
    for r, h in enumerate(hits, 1):
        c = h.chunk
        if c.doc_id == doc_id and c.start <= pos < c.end:
            return r
    return None


def recall_at(ranks: list[int | None], k: int) -> float:
    return float(np.mean([r is not None and r <= k for r in ranks])) if ranks else 0.0


def mrr(ranks: list[int | None], k: int = 10) -> float:
    return float(np.mean([1 / r if r is not None and r <= k else 0.0 for r in ranks])) if ranks else 0.0


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


def roc_auc(pos: list[float], neg: list[float]) -> float:
    """P(score of a random positive > score of a random negative), ties count half."""
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())
