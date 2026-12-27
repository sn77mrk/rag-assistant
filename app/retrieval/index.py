"""Document index: chunks + BM25 + dense vectors, with hybrid retrieval and reranking.

Retrieval modes
  bm25    lexical (Okapi BM25)
  dense   cosine similarity of sentence embeddings (exact search over a NumPy matrix)
  hybrid  Reciprocal Rank Fusion of both candidate lists (score = sum 1 / (rrf_k + rank))
Optionally a cross-encoder reranks the fused candidates; its score also drives abstention.

The index is persisted as chunks.jsonl + embeddings.npy. Writes are copy-on-write under a lock: a writer builds new
chunk list / matrix / BM25 objects and swaps them in, so readers take a consistent snapshot without holding the lock
while they score (queries run in parallel; uploads never block or corrupt a running search)."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.ingest.chunker import Chunk, chunk_text

from .bm25 import BM25
from .embedder import Embedder, Reranker


@dataclass
class Hit:
    chunk: Chunk
    score: float              # fused / dense / bm25 score used for ranking before reranking
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk.chunk_id, "doc_id": self.chunk.doc_id, "text": self.chunk.text,
                "score": round(float(self.score), 5),
                "rerank_score": None if self.rerank_score is None else round(float(self.rerank_score), 4)}


class DocumentIndex:
    def __init__(self, embedder: Embedder, reranker: Reranker | None = None, chunk_size: int = 800,
                 chunk_overlap: int = 100, rrf_k: int = 60):
        self.embedder, self.reranker = embedder, reranker
        self.chunk_size, self.chunk_overlap, self.rrf_k = chunk_size, chunk_overlap, rrf_k
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, embedder.dim), dtype=np.float32)
        self.bm25 = BM25()
        self.docs: dict[str, dict] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ writes
    def add_document(self, doc_id: str, text: str, meta: dict | None = None) -> int:
        chunks = chunk_text(doc_id, text, self.chunk_size, self.chunk_overlap, meta)
        vecs = self.embedder.encode([c.text for c in chunks]) if chunks else np.zeros((0, self.embedder.dim), np.float32)
        with self._lock:
            if doc_id in self.docs:
                self._delete_locked(doc_id)
            bm = self.bm25.copy()
            bm.add([c.text for c in chunks])
            self.chunks = self.chunks + chunks
            self.vectors = np.vstack([self.vectors, vecs]) if len(self.vectors) else vecs
            self.bm25 = bm
            self.docs = dict(self.docs)
            self.docs[doc_id] = {"doc_id": doc_id, "n_chunks": len(chunks), "n_chars": len(text),
                                 "added_at": time.time(), **(meta or {})}
        return len(chunks)

    def add_documents(self, docs: list[tuple[str, str, dict]], batch_size: int = 256) -> int:
        """Bulk load (encodes all chunks in large batches - much faster than one document at a time)."""
        all_chunks = [c for doc_id, text, meta in docs for c in chunk_text(doc_id, text, self.chunk_size, self.chunk_overlap, meta)]
        vecs = [self.embedder.encode([c.text for c in all_chunks[i:i + batch_size]]) for i in range(0, len(all_chunks), batch_size)]
        vecs = np.vstack(vecs) if vecs else np.zeros((0, self.embedder.dim), np.float32)
        with self._lock:
            for doc_id, _, _ in docs:
                if doc_id in self.docs:
                    self._delete_locked(doc_id)
            bm = self.bm25.copy()
            bm.add([c.text for c in all_chunks])
            self.chunks = self.chunks + all_chunks
            self.vectors = np.vstack([self.vectors, vecs]) if len(self.vectors) else vecs
            self.bm25 = bm
            self.docs = dict(self.docs)
            for doc_id, text, meta in docs:
                self.docs[doc_id] = {"doc_id": doc_id, "n_chunks": sum(c.doc_id == doc_id for c in all_chunks),
                                     "n_chars": len(text), "added_at": time.time(), **(meta or {})}
        return len(all_chunks)

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.docs:
                return False
            self._delete_locked(doc_id)
            return True

    def _delete_locked(self, doc_id: str) -> None:
        keep = np.array([c.doc_id != doc_id for c in self.chunks], dtype=bool)
        bm = self.bm25.copy()
        bm.remove_docs(keep)
        self.chunks = [c for c, k in zip(self.chunks, keep) if k]
        self.vectors = self.vectors[keep]
        self.bm25 = bm
        self.docs = {k: v for k, v in self.docs.items() if k != doc_id}

    # ------------------------------------------------------------------ reads
    def _rank(self, scores: np.ndarray, k: int) -> list[int]:
        k = min(k, len(scores))
        if k == 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        return idx[np.argsort(-scores[idx], kind="stable")].tolist()

    def search(self, query: str, k: int = 5, mode: str = "hybrid", candidate_k: int = 30, rerank: bool = False,
               doc_ids: list[str] | None = None) -> list[Hit]:
        with self._lock:  # snapshot only; scoring happens outside the lock
            chunks, vectors, bm25 = self.chunks, self.vectors, self.bm25
        if not chunks:
            return []
        allow = None if not doc_ids else np.array([c.doc_id in set(doc_ids) for c in chunks])
        bm = dense = None
        if mode in ("bm25", "hybrid"):
            bm = bm25.scores(query)
        if mode in ("dense", "hybrid"):
            qv = self.embedder.encode([query])[0]
            dense = vectors @ qv
        if allow is not None:
            for arr in (bm, dense):
                if arr is not None:
                    arr[~allow] = -np.inf
        ck = max(candidate_k, k)
        if mode == "bm25":
            ranked = [(i, float(bm[i])) for i in self._rank(bm, ck) if bm[i] > 0]
        elif mode == "dense":
            ranked = [(i, float(dense[i])) for i in self._rank(dense, ck) if np.isfinite(dense[i])]
        elif mode == "hybrid":
            fused: dict[int, float] = {}
            for arr in (bm, dense):
                order = [i for i in self._rank(arr, ck) if np.isfinite(arr[i]) and (arr is not bm or arr[i] > 0)]
                for r, i in enumerate(order):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:ck]
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        hits = [Hit(chunks[i], s) for i, s in ranked]
        if rerank and self.reranker is not None and hits:
            rs = self.reranker.score(query, [h.chunk.text for h in hits])
            for h, s in zip(hits, rs):
                h.rerank_score = float(s)
            hits.sort(key=lambda h: -h.rerank_score)
        return hits[:k]

    def list_documents(self) -> list[dict]:
        with self._lock:
            return sorted(self.docs.values(), key=lambda d: d["doc_id"])

    def get_chunk(self, doc_id: str, index: int) -> Chunk | None:
        with self._lock:
            return next((c for c in self.chunks if c.doc_id == doc_id and c.index == index), None)

    @property
    def size(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with (p / "chunks.jsonl").open("w") as f:
                for c in self.chunks:
                    f.write(json.dumps(asdict(c)) + "\n")
            np.save(p / "embeddings.npy", self.vectors)
            (p / "docs.json").write_text(json.dumps(self.docs))

    def load(self, path: str | Path) -> bool:
        p = Path(path)
        if not (p / "chunks.jsonl").exists():
            return False
        chunks = [Chunk(**json.loads(line)) for line in (p / "chunks.jsonl").read_text().splitlines() if line]
        vectors = np.load(p / "embeddings.npy")
        if vectors.shape[1:] != (self.embedder.dim,):
            raise ValueError("saved embeddings do not match the embedding model - rebuild the index")
        with self._lock:
            self.chunks, self.vectors = chunks, vectors
            self.bm25 = BM25()
            self.bm25.add([c.text for c in chunks])
            self.docs = json.loads((p / "docs.json").read_text())
        return True
