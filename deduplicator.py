"""
deduplicator.py — The Puddle Times
Stage 1: Fuzzy deduplication of similar news stories.

Uses thefuzz to detect articles with near-identical headlines
(e.g., the same wire story republished by multiple outlets)
and keeps only the one from the highest-authority source.
"""

import logging
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)


def deduplicate(articles: list[dict], threshold: int = 80) -> list[dict]:
    """
    Remove near-duplicate articles based on title similarity.

    For each group of duplicates (title similarity >= threshold),
    keep the article from the source with the highest authority score.

    Args:
        articles:   List of article dicts from scraper.py.
        threshold:  Similarity threshold (0–100). Default 80.

    Returns:
        Deduplicated list of article dicts.
    """
    if not articles:
        return []

    kept = []
    used = [False] * len(articles)

    for i, article in enumerate(articles):
        if used[i]:
            continue

        # Find all articles similar to this one
        group = [article]
        group_indices = [i]

        for j in range(i + 1, len(articles)):
            if used[j]:
                continue
            similarity = fuzz.token_sort_ratio(
                article["title"].lower(),
                articles[j]["title"].lower()
            )
            if similarity >= threshold:
                group.append(articles[j])
                group_indices.append(j)

        # From the group, keep the one with the highest source authority
        best = max(group, key=lambda a: a.get("source_authority", 0))
        kept.append(best)

        # Mark all group members as used
        for idx in group_indices:
            used[idx] = True

    removed = len(articles) - len(kept)
    logger.info(f"Deduplication: {len(articles)} → {len(kept)} articles ({removed} duplicates removed)")
    return kept
