"""Okapi BM25 over an inverted index (no external dependency)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .embedder import tokenize

STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the to was were what when where "
                 "which who whom why how with did does do this these those".split())


def terms(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOP]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # term -> [(doc, tf)]
        self.doc_len: list[int] = []

    def add(self, texts: list[str]) -> None:
        for text in texts:
            d = len(self.doc_len)
            tf = Counter(terms(text))
            self.doc_len.append(sum(tf.values()))
            for t, c in tf.items():
                self.postings[t].append((d, c))

    def copy(self) -> "BM25":
        new = BM25(self.k1, self.b)
        new.postings = defaultdict(list, {t: list(p) for t, p in self.postings.items()})
        new.doc_len = list(self.doc_len)
        return new

    def remove_docs(self, keep: np.ndarray) -> None:
        """Rebuild postings keeping rows where keep[i] is True (ids are re-numbered densely)."""
        new_id = np.cumsum(keep) - 1
        postings = defaultdict(list)
        for t, plist in self.postings.items():
            kept = [(int(new_id[d]), c) for d, c in plist if keep[d]]
            if kept:
                postings[t] = kept
        self.postings = postings
        self.doc_len = [n for n, k in zip(self.doc_len, keep) if k]

    def scores(self, query: str) -> np.ndarray:
        n = len(self.doc_len)
        out = np.zeros(n, dtype=np.float32)
        if n == 0:
            return out
        avg = sum(self.doc_len) / n
        for t in set(terms(query)):
            plist = self.postings.get(t)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for d, tf in plist:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[d] / avg)
                out[d] += idf * tf * (self.k1 + 1) / denom
        return out
