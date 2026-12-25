"""
text_embedder.py — The Puddle Times
Shared local embedding singletons (0 API calls, 0 tokens):
  - all-MiniLM-L6-v2               : Stage 1 event dedup & editorial scoring
  - google/siglip2-base-patch16-224 : Stage 2 visual-text scoring & image MMR embeddings
"""

import logging
import os

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
SIGLIP_MODEL_NAME = "google/siglip2-base-patch16-224"
_MODEL = None
_SIGLIP_MODEL = None
_SIGLIP_PROCESSOR = None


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


def get_siglip_encoder():
    """Lazily load and cache local google/siglip2-base-patch16-224 (model, processor)."""
    global _SIGLIP_MODEL, _SIGLIP_PROCESSOR
    if _SIGLIP_MODEL is None or _SIGLIP_PROCESSOR is None:
        from transformers import AutoModel, AutoProcessor
        logger.info(f"Loading local multimodal SigLIP 2 model: {SIGLIP_MODEL_NAME}...")
        try:
            _SIGLIP_PROCESSOR = AutoProcessor.from_pretrained(SIGLIP_MODEL_NAME, local_files_only=True)
            _SIGLIP_MODEL = AutoModel.from_pretrained(SIGLIP_MODEL_NAME, local_files_only=True)
        except Exception:
            _SIGLIP_PROCESSOR = AutoProcessor.from_pretrained(SIGLIP_MODEL_NAME)
            _SIGLIP_MODEL = AutoModel.from_pretrained(SIGLIP_MODEL_NAME)
        _SIGLIP_MODEL.eval()
    return _SIGLIP_MODEL, _SIGLIP_PROCESSOR


def get_clip_embedder():
    """Backward-compatible alias returning the cached SigLIP 2 (model, processor) tuple."""
    return get_siglip_encoder()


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


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _unwrap_feature_tensor(out):
    """Extract a 2D feature tensor from a raw tensor or transformers v5 ModelOutput."""
    if hasattr(out, "detach"):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if val is not None:
            return val
    last_hidden = getattr(out, "last_hidden_state", None)
    if last_hidden is not None:
        if getattr(last_hidden, "ndim", None) == 3 or (
            hasattr(last_hidden, "shape") and len(last_hidden.shape) == 3
        ):
            return last_hidden[:, 0]
        return last_hidden
    if isinstance(out, (tuple, list)) and out:
        return out[0]
    return out


def _to_numpy(tensor) -> np.ndarray:
    unwrapped = _unwrap_feature_tensor(tensor)
    if hasattr(unwrapped, "detach"):
        return unwrapped.detach().cpu().numpy().astype(np.float32)
    return np.asarray(unwrapped, dtype=np.float32)


def encode_images_with_siglip(images: list[Image.Image]) -> np.ndarray:
    """Return L2-normalized SigLIP 2 image embeddings for a list of PIL Images."""
    if not images:
        return np.zeros((0, 768), dtype=np.float32)
    import torch

    model, processor = get_siglip_encoder()
    rgb_imgs = [im.convert("RGB") for im in images]
    inputs = processor(images=rgb_imgs, return_tensors="pt")
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
    return _l2_normalize(_to_numpy(feats))


def encode_text_with_siglip(texts: list[str]) -> np.ndarray:
    """Return L2-normalized SigLIP 2 text embeddings for a list of prompts."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    import torch

    model, processor = get_siglip_encoder()
    inputs = processor(
        text=texts,
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
    return _l2_normalize(_to_numpy(feats))


def score_images_with_siglip(
    images: list[Image.Image],
    positive_prompt: str,
) -> tuple[list[float], np.ndarray]:
    """
    Score PIL Images directly against `positive_prompt` using SigLIP 2 (no negative
    aesthetic vector). Returns (scores, normalized_image_embeddings).
    """
    if not images:
        return [], np.zeros((0, 768), dtype=np.float32)
    img_embs = encode_images_with_siglip(images)
    txt_embs = encode_text_with_siglip([positive_prompt])
    scores = (img_embs @ txt_embs[0]).tolist()
    return [float(s) for s in scores], img_embs


def score_images_with_clip(
    images: list[Image.Image],
    positive_prompt: str,
) -> list[float]:
    """Direct SigLIP 2 image-text similarity scores (no negative aesthetic vector)."""
    scores, _ = score_images_with_siglip(images, positive_prompt)
    return scores
