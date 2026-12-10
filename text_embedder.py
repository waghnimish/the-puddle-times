"""
text_embedder.py — The Puddle Times
Shared local SentenceTransformer singleton (0 API calls, 0 tokens).
"""

import logging
import os

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
_MODEL = None


def get_embedder():
    """Lazily load and cache the local all-MiniLM-L6-v2 SentenceTransformer."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading local embedding model: {MODEL_NAME}...")
        try:
            _MODEL = SentenceTransformer(MODEL_NAME, local_files_only=True)
        except Exception:
            _MODEL = SentenceTransformer(MODEL_NAME)
    return _MODEL


def encode_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Return L2-normalized float32 embeddings of shape (N, D)."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    model = get_embedder()
    embs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embs, dtype=np.float32)
