"""Pluggable embedding backends for semantic caching."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

_WORD_RE = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    """Minimal protocol for text embedding backends."""

    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts into L2-normalized float vectors."""
        ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}.")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _signed_hash(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    idx = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return idx, sign


class HashEmbedder:
    """Deterministic L2-normalized token + char-3gram hash embedder for offline CI/tests."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive.")
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in _WORD_RE.findall(text.lower()):
                idx, sign = _signed_hash(f"w:{tok}", self.dim)
                vec[idx] += 2.0 * sign
                if len(tok) >= 3:
                    for i in range(len(tok) - 2):
                        t_idx, t_sign = _signed_hash(f"c:{tok[i : i + 3]}", self.dim)
                        vec[t_idx] += 0.5 * t_sign
            vectors.append(_l2_normalize(vec))
        return vectors


class FastEmbedder:
    """Lazy ONNX CPU embedder backed by fastembed (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model: object | None = None

    def _load(self) -> object:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        raw_vectors = list(model.embed(list(texts)))  # type: ignore[attr-defined]
        out: list[list[float]] = []
        for raw in raw_vectors:
            vec = [float(x) for x in raw]
            if len(vec) != self.dim:
                raise ValueError(f"Expected embedding dim {self.dim}, got {len(vec)}.")
            out.append(_l2_normalize(vec))
        return out


def create_embedder(kind: str = "fastembed", *, dim: int = 384) -> Embedder:
    """Instantiate an embedder by name ('fastembed' or 'hash')."""
    normalized = kind.strip().lower()
    if normalized == "hash":
        return HashEmbedder(dim=dim)
    if normalized == "fastembed":
        return FastEmbedder(dim=dim)
    raise ValueError(f"Unknown embedder kind {kind!r}; expected 'fastembed' or 'hash'.")
