"""Embedding backends. Vectors are L2-normalised float32, so cosine similarity is a dot product."""

from __future__ import annotations

import re
import zlib

import numpy as np

import config


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class OllamaEmbedder:
    def __init__(self, model: str = config.EMBED_MODEL, batch_size: int = 32):
        self.model = model
        self.batch_size = batch_size
        self.fingerprint = f"ollama:{model}:{config.DOC_PREFIX!r}:{config.QUERY_PREFIX!r}"

    def _embed(self, texts: list[str]) -> np.ndarray:
        import ollama  # lazy: offline tests and evals run without it installed

        embeddings = []
        for start in range(0, len(texts), self.batch_size):
            response = ollama.embed(
                model=self.model,
                input=texts[start : start + self.batch_size],
                keep_alive=config.KEEP_ALIVE,
            )
            embeddings.extend(response.embeddings)
        return _normalise(np.array(embeddings))

    def embed_documents(self, texts):
        return self._embed([config.DOC_PREFIX + text for text in texts])

    def embed_query(self, text):
        return self._embed([config.QUERY_PREFIX + text])[0]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder, used by tests and offline smoke runs.

    It has no semantic understanding; its scores say nothing about retrieval quality.
    """

    def __init__(self, dims: int = 512):
        self.dims = dims
        self.fingerprint = f"hash:{dims}"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dims, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = zlib.crc32(token.encode())
            vector[digest % self.dims] += 1.0 if (digest >> 16) & 1 else -1.0
            vector[(digest >> 8) % self.dims] += 0.5
        return vector

    def embed_documents(self, texts):
        if not texts:
            return np.zeros((0, self.dims), np.float32)
        return _normalise(np.stack([self._vector(text) for text in texts]))

    def embed_query(self, text):
        return _normalise(self._vector(text)[None, :])[0]


def get_embedder(kind: str | None = None):
    """Either backend exposes `fingerprint`, `embed_documents(texts)` and `embed_query(text)`."""
    kind = kind or config.EMBEDDER
    if kind == "hash":
        return HashEmbedder()
    if kind == "ollama":
        return OllamaEmbedder()
    raise ValueError(f"Unknown embedder: {kind}")
