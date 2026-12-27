"""Local embedding abstraction with FastEmbed support and deterministic offline fallback.

FastEmbed (BAAI/bge-small-en-v1.5 via ONNX) is used when installed and enabled.
For unit tests, CI, and environments without model weights, a deterministic local
hash/token-ngram embedder provides normalized fixed-dimension vectors so similarity
math and routing pipelines remain testable offline. Note: hash embeddings are NOT
a substitute for semantic model embeddings in production quality benchmarks.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D numeric vectors safely."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, score))


class Embedder(Protocol):
    """Protocol implemented by all text embedding backends."""

    backend_name: str
    model_name: str
    dimension: int

    def embed(self, text: str) -> np.ndarray:
        ...

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        ...


class DeterministicHashEmbedder:
    """Lightweight deterministic bag-of-words + character-trigram hash embedder.

    Produces L2-normalized vectors in O(len(text)) time on CPU with zero network
    downloads. Clearly marked as a fallback backend (`hash`) so benchmarks never
    confuse it with `BAAI/bge-small-en-v1.5`.
    """

    backend_name = "hash"

    def __init__(self, dimension: int = 384, model_name: str = "deterministic-hash-v1") -> None:
        self.dimension = dimension
        self.model_name = model_name

    def _featurize(self, text: str) -> list[tuple[str, float]]:
        lowered = text.lower().strip()
        tokens = _TOKEN_RE.findall(lowered)
        features: list[tuple[str, float]] = []
        for token in tokens:
            features.append((f"w:{token}", 2.0))
        for idx in range(len(tokens) - 1):
            features.append((f"bg:{tokens[idx]}_{tokens[idx + 1]}", 1.5))
        compact = " ".join(tokens)
        if len(compact) >= 3:
            for idx in range(len(compact) - 2):
                features.append((f"c3:{compact[idx:idx + 3]}", 0.35))
        return features

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for feature, weight in self._featurize(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(float(np.dot(vec, vec)))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self.embed(t) for t in texts]


class FastEmbedEmbedder:
    """Wrapper around FastEmbed (`BAAI/bge-small-en-v1.5` on ONNX Runtime)."""

    backend_name = "fastembed"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dimension: int = 384) -> None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        self.model_name = model_name
        self.dimension = dimension
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        raw_vectors = list(self._model.embed(texts))
        result: list[np.ndarray] = []
        for raw in raw_vectors:
            arr = np.asarray(raw, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr = arr / norm
            result.append(arr)
        return result


def build_embedder(
    backend: str = "auto",
    model_name: str = "BAAI/bge-small-en-v1.5",
    dimension: int = 384,
) -> Embedder:
    """Construct the requested embedder backend with safe fallback for `auto`."""
    normalized = backend.strip().lower()
    if normalized == "hash":
        return DeterministicHashEmbedder(dimension=dimension)
    if normalized == "fastembed":
        return FastEmbedEmbedder(model_name=model_name, dimension=dimension)
    if normalized == "auto":
        try:
            embedder = FastEmbedEmbedder(model_name=model_name, dimension=dimension)
            logger.info("Loaded FastEmbed model '%s'", model_name)
            return embedder
        except Exception as exc:
            logger.warning(
                "FastEmbed unavailable (%s); falling back to deterministic hash embedder. "
                "Do not report hash-embedder results as neural embedding benchmarks.",
                exc.__class__.__name__,
            )
            return DeterministicHashEmbedder(dimension=dimension)
    raise ValueError(f"Unsupported EMBEDDING_BACKEND '{backend}'")
