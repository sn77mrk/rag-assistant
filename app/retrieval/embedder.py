"""Embedding and reranking backends.

* SentenceTransformerEmbedder / CrossEncoderReranker - the real models (downloaded from Hugging Face on first use).
* HashingEmbedder / OverlapReranker - deterministic, dependency-free stand-ins used by tests and offline runs.
All embeddings are L2-normalised so a dot product is the cosine similarity."""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Bag of hashed unigrams + bigrams (feature hashing). Captures lexical overlap only - a test double."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, tok: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            for tok in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
                j, s = self._bucket(tok)
                out[i, j] += s
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 64, device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device or None)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension  # renamed in v6
        self.dim = get_dim()
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


class OverlapReranker:
    """Fraction of query terms present in the passage, shifted to look like cross-encoder logits."""

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        q = set(tokenize(query))
        return np.array([(len(q & set(tokenize(p))) / max(1, len(q))) * 10 - 5 for p in passages], dtype=np.float32)


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str | None = None):
        import inspect

        import torch
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device or None)
        # Return raw logits on every library version (v4+ applies a sigmoid by default for one-label models), so the
        # abstention threshold has the same meaning everywhere.
        params = inspect.signature(self.model.predict).parameters
        self._raw = ({"activation_fn": torch.nn.Identity()} if "activation_fn" in params else
                     {"activation_fct": torch.nn.Identity()} if "activation_fct" in params else {})

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(self.model.predict([(query, p) for p in passages], batch_size=32, show_progress_bar=False,
                                             **self._raw), dtype=np.float32)


def make_embedder(backend: str, model_name: str, device: str | None = None) -> Embedder:
    if backend == "hashing":
        return HashingEmbedder()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name, device=device)
    raise ValueError(f"unknown embedding backend {backend!r}")


def make_reranker(backend: str, model_name: str, device: str | None = None) -> Reranker:
    return OverlapReranker() if backend == "hashing" else CrossEncoderReranker(model_name, device=device)
