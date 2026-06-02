"""Local embedding engine using fastembed (no API key, no network calls after first download)."""
from __future__ import annotations

import os

import numpy as np

# Suppress Windows symlink warning from huggingface_hub (benign — model still downloads correctly)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from ..config import settings


class LocalEmbedder:
    """Lazy-loaded fastembed embedder. Model downloaded once (~33 MB for bge-small)."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.embedding_model
        self._model = None  # lazy

    def _load(self) -> None:
        if self._model is None:
            from fastembed import TextEmbedding  # type: ignore[import]
            self._model = TextEmbedding(self._model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return (N, dim) float32 array of unit-norm embeddings."""
        if not texts:
            return np.zeros((0, settings.embedding_dim), dtype=np.float32)
        self._load()
        vecs = list(self._model.embed(texts))   # type: ignore[union-attr]
        arr = np.array(vecs, dtype=np.float32)
        # Fastembed already normalises, but ensure it
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def embed_one(self, text: str) -> np.ndarray:
        """Return (dim,) float32 unit vector."""
        return self.embed([text])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two unit vectors (already normalised → just dot)."""
    return float(np.dot(a, b))


class MockEmbedder:
    """Deterministic fake embedder for tests — no model download needed."""

    dim: int = 384

    def embed_one(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        v = rng.random(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([self.embed_one(t) for t in texts], dtype=np.float32)
