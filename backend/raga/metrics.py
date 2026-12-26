"""Retrieval metrics for RAGA.

Computes Recall@K, MRR@K, and nDCG@K over verse-level (chapter, verse) results.
Binary relevance: a retrieved verse is relevant when its (chapter, verse) matches
the gold verse exactly.
"""

from __future__ import annotations

import math
import statistics
import time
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


def evaluate_retrieval(
    retrieve_fn: Any,
    questions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run a retrieval function over questions and aggregate Recall@K, MRR@K,
    nDCG@K, and latency percentiles. Binary relevance on (chapter, verse)."""
    ks = [1, 3, 5, 10]
    recall_counts = {k: 0 for k in ks}
    mrr_scores = {k: [] for k in ks}
    ndcg_scores = {k: [] for k in ks}
    latencies: list[float] = []
    failures = 0
    per_question: list[dict[str, Any]] = []

    for question in questions:
        query = question.get("question") or question.get("query", "")
        gold = _gold_tuple(question)

        start = time.perf_counter()
        try:
            context, metadata = retrieve_fn(query, n_results=10)
            elapsed_ms = (time.perf_counter() - start) * 1000
        except Exception:
            failures += 1
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)
            per_question.append({
                "id": question.get("id"),
                "question": query,
                "gold": list(gold) if gold else None,
                "error": "retrieval failed",
            })
            continue

        latencies.append(elapsed_ms)
        results = [_verse_key(m) for m in metadata]

        for k in ks:
            top_k = results[:k]
            if gold in top_k:
                recall_counts[k] += 1
            mrr_scores[k].append(mrr_at_k(results, gold, k))
            ndcg_scores[k].append(ndcg_at_k(results, gold, k))

        per_question.append({
            "id": question.get("id"),
            "question": query,
            "gold": list(gold) if gold else None,
            "retrieved_top10": results,
            "gold_in_top3": gold in results[:3],
            "latency_ms": round(elapsed_ms, 2),
        })

    n = len(questions)
    return {
        "n_questions": n,
        "failures": failures,
        "recall": {k: recall_counts[k] / n for k in ks},
        "recall_counts": recall_counts,
        "mrr": {k: sum(mrr_scores[k]) / n for k in ks},
        "ndcg": {k: sum(ndcg_scores[k]) / n for k in ks},
        "latency_p50_ms": round(_percentile(latencies, 0.50), 2) if latencies else 0.0,
        "latency_p95_ms": round(_percentile(latencies, 0.95), 2) if latencies else 0.0,
        "latency_mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "per_question": per_question,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = int(p * len(s))
    idx = min(idx, len(s) - 1)
    return s[idx]


def _gold_tuple(question: dict[str, Any]) -> tuple[int, int] | None:
    gold = question.get("gold")
    if isinstance(gold, list) and len(gold) > 0:
        first = gold[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            return int(first[0]), int(first[1])
    return None
