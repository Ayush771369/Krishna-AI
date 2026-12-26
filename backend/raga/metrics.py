"""Retrieval metrics for RAGA.

Computes Recall@K, MRR@K, and nDCG@K over verse-level (chapter, verse) results.
Binary relevance: a retrieved verse is relevant when its (chapter, verse) matches
the gold verse exactly.
"""

from __future__ import annotations

import math
from typing import Any


def _verse_key(meta: dict[str, Any]) -> tuple[int, int]:
    """Normalize a metadata dict into a (chapter, verse) tuple."""
    return int(meta["chapter"]), int(meta["verse"])


def recall_at_k(results: list[tuple[int, int]], gold: tuple[int, int], k: int) -> float:
    """1.0 if gold appears in the top-k results, else 0.0 (binary relevance)."""
    if k <= 0:
        return 0.0
    return 1.0 if gold in results[:k] else 0.0


def mrr_at_k(results: list[tuple[int, int]], gold: tuple[int, int], k: int) -> float:
    """Reciprocal rank of the first gold hit within top-k, else 0.0."""
    if k <= 0:
        return 0.0
    for rank, verse in enumerate(results[:k], start=1):
        if verse == gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(results: list[tuple[int, int]], gold: tuple[int, int], k: int) -> float:
    """Binary-relevance nDCG@K. One gold verse per question, so IDCG = 1.0."""
    if k <= 0:
        return 0.0
    dcg = 0.0
    for i, verse in enumerate(results[:k], start=1):
        rel = 1.0 if verse == gold else 0.0
        dcg += (2.0 ** rel - 1.0) / math.log2(i + 1)
    idcg = 1.0  # gold at position 1 -> (2^1 - 1) / log2(2) = 1.0
    return dcg / idcg if idcg > 0 else 0.0
