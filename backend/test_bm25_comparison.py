"""
BM25 vs Dense retrieval comparison — Krishna AI backend
=========================================================

Runs both dense (Chroma semantic) and BM25 (keyword) retrieval on all 41
eval questions and reports Recall@K, MRR@K, nDCG@K for each.

Usage:
    cd backend
    python test_bm25_comparison.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag import retrieve_verses, retrieve_verses_bm25, retrieve_verses_hybrid  # type: ignore

EVAL_FILE = Path(__file__).resolve().parent / "eval_questions.json"
KS = [1, 3, 5, 10]


def _gold_tuple(question: dict[str, Any]) -> tuple[int, int]:
    gold = question["gold"]
    if isinstance(gold, list) and len(gold) > 0:
        first = gold[0]
        if isinstance(first, list):
            return int(first[0]), int(first[1])
    raise ValueError(f"Unsupported gold format: {gold}")


def _verse_key(meta: dict[str, Any]) -> tuple[int, int]:
    return int(meta["chapter"]), int(meta["verse"])


def _reciprocal_rank(results: list[tuple[int, int]], gold: tuple[int, int], k: int) -> float:
    for rank, verse in enumerate(results[:k], start=1):
        if verse == gold:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(results: list[tuple[int, int]], gold: tuple[int, int], k: int) -> float:
    dcg = 0.0
    for i, verse in enumerate(results[:k], start=1):
        rel = 1.0 if verse == gold else 0.0
        dcg += (2.0 ** rel - 1.0) / math.log2(i + 1)
    idcg = 1.0
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retriever(retrieve_fn, questions: list[dict[str, Any]]) -> dict[str, Any]:
    recall_counts = {k: 0 for k in KS}
    mrr_scores = {k: [] for k in KS}
    ndcg_scores = {k: [] for k in KS}
    latencies: list[float] = []
    failures = 0
    per_question: list[dict[str, Any]] = []

    for idx, q in enumerate(questions, start=1):
        qid = q.get("id", f"q{idx:02d}")
        query = q.get("question") or q.get("query", "")
        gold = _gold_tuple(q)

        import time
        start = time.perf_counter()
        try:
            context, metadata = retrieve_fn(query, n_results=10)
            elapsed_ms = (time.perf_counter() - start) * 1000
        except Exception as exc:
            failures += 1
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)
            per_question.append({
                "id": qid, "question": query, "gold": list(gold), "error": str(exc)
            })
            continue

        latencies.append(elapsed_ms)
        results = [_verse_key(m) for m in metadata]

        for k in KS:
            if gold in results[:k]:
                recall_counts[k] += 1
            mrr_scores[k].append(_reciprocal_rank(results, gold, k))
            ndcg_scores[k].append(_ndcg_at_k(results, gold, k))

        per_question.append({
            "id": qid, "question": query, "gold": list(gold),
            "retrieved_top10": results, "latency_ms": round(elapsed_ms, 2),
        })

    n = len(questions)
    return {
        "n": n, "failures": failures,
        "recall": {k: recall_counts[k] / n for k in KS},
        "recall_counts": recall_counts,
        "mrr": {k: sum(mrr_scores[k]) / n for k in KS},
        "ndcg": {k: sum(ndcg_scores[k]) / n for k in KS},
        "p50_ms": round(sorted(latencies)[int(0.50 * len(latencies))], 2) if latencies else 0,
        "p95_ms": round(sorted(latencies)[min(int(0.95 * len(latencies)), len(latencies) - 1)], 2) if latencies else 0,
        "per_question": per_question,
    }


def main() -> None:
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print("=" * 72)
    print("BM25 vs DENSE — Retrieval Comparison (41 questions)")
    print("=" * 72)
    print()

    dense = evaluate_retriever(retrieve_verses, questions)
    bm25 = evaluate_retriever(retrieve_verses_bm25, questions)
    hybrid = evaluate_retriever(retrieve_verses_hybrid, questions)

    print(f"{'Metric':<14} {'Dense':>10} {'BM25':>10} {'Hybrid':>10} {'H-D':>8}")
    print("-" * 72)

    for k in KS:
        d = dense["recall"][k] * 100
        b = bm25["recall"][k] * 100
        h = hybrid["recall"][k] * 100
        print(f"{'Recall@'+str(k):<14} {d:>9.1f}% {b:>9.1f}% {h:>9.1f}% {h-d:>+8.1f}%")

    for k in KS:
        d = dense["mrr"][k]
        b = bm25["mrr"][k]
        h = hybrid["mrr"][k]
        print(f"{'MRR@'+str(k):<14} {d:>10.4f} {b:>10.4f} {h:>10.4f} {h-d:>+8.4f}")

    for k in KS:
        d = dense["ndcg"][k]
        b = bm25["ndcg"][k]
        h = hybrid["ndcg"][k]
        print(f"{'nDCG@'+str(k):<14} {d:>10.4f} {b:>10.4f} {h:>10.4f} {h-d:>+8.4f}")

    print()
    print(f"{'Latency p50 (ms)':<14} {dense['p50_ms']:>10} {bm25['p50_ms']:>10} {hybrid['p50_ms']:>10}")
    print(f"{'Latency p95 (ms)':<14} {dense['p95_ms']:>10} {bm25['p95_ms']:>10} {hybrid['p95_ms']:>10}")
    print(f"{'Failures':<14} {dense['failures']:>10} {bm25['failures']:>10} {hybrid['failures']:>10}")
    print()

    # Per-question comparison: where hybrid beats dense
    print("-" * 72)
    print("QUESTIONS WHERE HYBRID BEATS DENSE (gold rank improved)")
    print("-" * 72)
    improvements = 0
    regressions = 0
    hybrid_only = 0
    dense_only = 0
    for dq, hq in zip(dense["per_question"], hybrid["per_question"]):
        if "error" in dq or "error" in hq:
            continue
        d_rank = dq["retrieved_top10"].index(tuple(dq["gold"])) + 1 if tuple(dq["gold"]) in dq["retrieved_top10"] else 999
        h_rank = hq["retrieved_top10"].index(tuple(hq["gold"])) + 1 if tuple(hq["gold"]) in hq["retrieved_top10"] else 999
        d_has = tuple(dq["gold"]) in dq["retrieved_top10"]
        h_has = tuple(hq["gold"]) in hq["retrieved_top10"]
        if h_rank < d_rank:
            improvements += 1
            print(f"  [{dq['id']}] dense rank {d_rank} -> hybrid rank {h_rank} : {dq['question'][:70]}")
        elif h_rank > d_rank:
            regressions += 1
        if h_has and not d_has:
            hybrid_only += 1
        if d_has and not h_has:
            dense_only += 1
    print(f"\n  Hybrid improves rank on {improvements} questions, regresses on {regressions}.")
    print(f"  Hybrid-only finds (not in dense top-10): {hybrid_only}")
    print(f"  Dense-only finds (not in hybrid top-10): {dense_only}")

    # Where hybrid finds gold but dense doesn't (top-10)
    print()
    print("-" * 72)
    print("QUESTIONS WHERE HYBRID FINDS GOLD IN TOP-10 BUT DENSE DOES NOT")
    print("-" * 72)
    for dq, hq in zip(dense["per_question"], hybrid["per_question"]):
        if "error" in dq or "error" in hq:
            continue
        d_has = tuple(dq["gold"]) in dq["retrieved_top10"]
        h_has = tuple(hq["gold"]) in hq["retrieved_top10"]
        if h_has and not d_has:
            print(f"  [{dq['id']}] {dq['question'][:70]}")
            print(f"      Gold: {dq['gold'][0]}.{dq['gold'][1]} | Hybrid top-3: {[list(v) for v in hq['retrieved_top10'][:3]]}")

    # Where dense finds gold but hybrid doesn't
    print()
    print("-" * 72)
    print("QUESTIONS WHERE DENSE FINDS GOLD IN TOP-10 BUT HYBRID DOES NOT")
    print("-" * 72)
    for dq, hq in zip(dense["per_question"], hybrid["per_question"]):
        if "error" in dq or "error" in hq:
            continue
        d_has = tuple(dq["gold"]) in dq["retrieved_top10"]
        h_has = tuple(hq["gold"]) in hq["retrieved_top10"]
        if d_has and not h_has:
            print(f"  [{dq['id']}] {dq['question'][:70]}")
            print(f"      Gold: {dq['gold'][0]}.{dq['gold'][1]} | Dense top-3: {[list(v) for v in dq['retrieved_top10'][:3]]}")


if __name__ == "__main__":
    main()
