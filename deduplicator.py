"""
deduplicator.py — The Puddle Times
Stage 1: Two-layer event deduplication (lexical + semantic clustering).

Layer 1: rapidfuzz token-set ratio (>= 80) catches syndicated reprints.
Layer 2: all-MiniLM-L6-v2 cosine similarity (>= 0.78) clusters coverage of the
         same underlying event across outlets into 1 slot, keeping the richest
         representative and attaching alternate_sources for Stage 2 cross-checks.
"""

import logging
import re

import numpy as np
from rapidfuzz import fuzz

from text_embedder import encode_texts

logger = logging.getLogger(__name__)


def _richness_key(article: dict) -> tuple:
    """
    Prefer non-discovery anchor articles on ties, higher concrete fact density,
    and fuller extracted text so Stage 2 has rich source material.
    """
    text = article.get("content") or article.get("summary") or ""
    num_hits = len(re.findall(r"\b\d+(?:\.\d+)?%?\b", text[:2500]))
    is_anchor = 0 if article.get("is_discovery") else 1
    return (
        is_anchor,
        min(num_hits, 20),
        min(len(text), 4000),
    )


def deduplicate(
    articles: list[dict],
    lexical_threshold: int = 80,
    semantic_threshold: float = 0.68,
) -> list[dict]:
    """
    Cluster near-duplicate & same-event articles.
    Keeps the single richest representative per event and attaches
    `alternate_sources` for Stage 2 cross-referencing.
    """
    if not articles:
        return []

    n = len(articles)
    # Build concise event signatures (title + lead 250 chars) for semantic clustering
    sigs = [
        f"{a.get('title', '')}. {(a.get('content') or a.get('summary') or '')[:250]}"
        for a in articles
    ]
    embs = encode_texts(sigs)
    sim_matrix = embs @ embs.T

    used = [False] * n
    kept = []

    for i in range(n):
        if used[i]:
            continue

        group_indices = [i]
        title_i = articles[i].get("title", "").lower()

        for j in range(i + 1, n):
            if used[j]:
                continue
            title_j = articles[j].get("title", "").lower()
            lex_sim = fuzz.token_set_ratio(title_i, title_j)
            sem_sim = float(sim_matrix[i, j])

            if lex_sim >= lexical_threshold or sem_sim >= semantic_threshold:
                group_indices.append(j)

        for idx in group_indices:
            used[idx] = True

        group = [articles[idx] for idx in group_indices]
        best = max(group, key=_richness_key)
        best_url = best.get("canonical_url") or best.get("url", "")

        alternates = [
            {
                "title": a.get("title", ""),
                "url": a.get("canonical_url") or a.get("url", ""),
                "source_name": a.get("source_name", ""),
            }
            for a in group
            if (a.get("canonical_url") or a.get("url", "")) != best_url
        ]
        best["alternate_sources"] = alternates[:4]
        kept.append(best)

    removed = n - len(kept)
    logger.info(
        f"Two-layer event dedup: {n} → {len(kept)} unique events "
        f"({removed} duplicates clustered)"
    )
    return kept
