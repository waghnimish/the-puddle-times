"""
text_embedder.py — The Puddle Times
Shared local SentenceTransformer singletons (0 API calls, 0 tokens):
  - all-MiniLM-L6-v2  : Stage 1 event dedup & editorial scoring
  - clip-ViT-B-32     : Stage 2 multimodal visual/B-roll pixel ranking
"""

import logging
import os

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "clip-ViT-B-32"
_MODEL = None
_CLIP_MODEL = None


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


def get_clip_embedder():
    """Lazily load and cache the local clip-ViT-B-32 multimodal model."""
    global _CLIP_MODEL
    if _CLIP_MODEL is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading local multimodal CLIP model: {CLIP_MODEL_NAME}...")
        try:
            _CLIP_MODEL = SentenceTransformer(CLIP_MODEL_NAME, local_files_only=True)
        except Exception:
            _CLIP_MODEL = SentenceTransformer(CLIP_MODEL_NAME)
    return _CLIP_MODEL


def encode_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Return L2-normalized float32 embeddings of shape (N, 384)."""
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


def score_images_with_clip(
    images: list[Image.Image],
    positive_prompt: str,
    negative_prompt: str = "cartoon illustration 3d render anime vector clipart infographic text chart watermark logo",
    neg_weight: float = 0.35,
) -> list[float]:
    """
    Score PIL Images against a positive documentary prompt (minus an optional
    negative aesthetic vector) using local clip-ViT-B-32 (0 API calls).
    Returns one float score per image in input order.
    """
    if not images:
        return []
    model = get_clip_embedder()
    rgb_imgs = [im.convert("RGB") for im in images]
    img_embs = np.asarray(
        model.encode(rgb_imgs, batch_size=16, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    prompts = [positive_prompt] + ([negative_prompt] if negative_prompt else [])
    txt_embs = np.asarray(
        model.encode(prompts, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    pos_scores = img_embs @ txt_embs[0]
    if negative_prompt and len(txt_embs) > 1:
        neg_scores = img_embs @ txt_embs[1]
        scores = pos_scores - neg_weight * neg_scores
    else:
        scores = pos_scores
    return [float(s) for s in scores]
