"""Local multilingual dense embeddings via FastEmbed (ONNX CPU, zero cloud calls)."""

from __future__ import annotations

import numpy as np
from fastembed import TextEmbedding

from .config import settings


class LocalEmbedder:
    """Lazy-loaded local multilingual embedder with proper E5 query/passage prefixes."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model: TextEmbedding | None = None

    @property
    def model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    @property
    def _is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        prefixed = [f"passage: {t[:16000]}" if self._is_e5 else t[:16000] for t in texts]
        vecs = list(self.model.embed(prefixed))
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def embed_query(self, query: str) -> np.ndarray:
        q = f"query: {query}" if self._is_e5 else query
        vec = next(self.model.embed([q]))
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr

    @staticmethod
    def serialize(vec: np.ndarray) -> bytes:
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def deserialize(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)
