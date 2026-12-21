"""
RAG Evaluation Test Suite — Krishna AI backend
================================================

Covers the metrics requested by the user:

Retrieval (retriever only, no LLM needed):
  - Recall@K   : did we retrieve the relevant (gold) verse?
  - MRR        : how highly did the first relevant result rank?
  - nDCG@K     : how good is the overall ranking?

Generation (LLM-as-judge, needs GOOGLE_STUDIO_API_KEY):
  - Faithfulness     : is the answer supported by retrieved evidence?
  - Answer correctness: does it answer the question correctly?
  - Citation accuracy: do citations actually support the claims?
  - Abstention accuracy: does it avoid answering unsupported questions?

System:
  - p50/p95 latency : response speed
  - Cost per query  : estimate (Groq)
  - Failure rate    : system reliability

Usage:
    cd backend
    python test_rag_evaluation.py
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Ensure backend dir is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from rag import retrieve_verses, retrieve_verses_hybrid  # type: ignore
except Exception as exc:  # pragma: no cover - import guard
    print(f"WARNING: could not import retrieve_verses from rag: {exc}")
    retrieve_verses = None  # type: ignore

try:
    from llm import generate_response  # type: ignore
except Exception as exc:  # pragma: no cover - import guard
    print(f"WARNING: could not import generate_response from llm: {exc}")
    generate_response = None  # type: ignore

EVAL_FILE = Path(__file__).resolve().parent / "eval_questions.json"

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_questions() -> list[dict[str, Any]]:
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _gold_tuple(question: dict[str, Any]) -> tuple[int, int]:
    gold = question["gold"]
    if isinstance(gold, list) and len(gold) > 0:
        first = gold[0]
        if isinstance(first, list):
            return int(first[0]), int(first[1])
        return int(first[0]), int(first[1]) if len(first) > 1 else (int(first[0]), 0)
    raise ValueError(f"Unsupported gold format: {gold}")


def _verse_key(meta: dict[str, Any]) -> tuple[int, int]:
    return int(meta["chapter"]), int(meta["verse"])


def _reciprocal_rank(results: list[tuple[int, int]], gold: tuple[int, int], k: int) -> float:
    for rank, verse in enumerate(results[:k], start=1):
        if verse == gold:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(results: list[tuple[int, int]], gold: tuple[int, int], k: int) -> float:
    """Binary-relevance nDCG. Exactly one gold verse per question."""
    dcg = 0.0
    for i, verse in enumerate(results[:k], start=1):
        rel = 1.0 if verse == gold else 0.0
        dcg += (2.0 ** rel - 1.0) / math.log2(i + 1)
    # Ideal: gold at position 1 -> (2^1 - 1) / log2(2) = 1.0
    idcg = 1.0
    return dcg / idcg if idcg > 0 else 0.0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = int(p * len(s))
    idx = min(idx, len(s) - 1)
    return s[idx]


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------


def run_retrieval_metrics(retrieve_fn, questions: list[dict[str, Any]]) -> dict[str, Any]:
    if retrieve_fn is None:
        return {"error": "retrieve function not importable"}

    ks = [1, 3, 5, 10]
    recall_counts = {k: 0 for k in ks}
    mrr_scores = {k: [] for k in ks}
    ndcg_scores = {k: [] for k in ks}
    latencies: list[float] = []
    failures = 0
    per_question: list[dict[str, Any]] = []

    for idx, question in enumerate(questions, start=1):
        query = question.get("question") or question.get("query", "")
        gold = _gold_tuple(question)

        start = time.perf_counter()
        try:
            context, metadata = retrieve_fn(query, n_results=10)
            elapsed_ms = (time.perf_counter() - start) * 1000
        except Exception as exc:  # pragma: no cover - runtime guard
            failures += 1
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)
            per_question.append({
                "id": question.get("id", f"q{idx:02d}"),
                "question": query,
                "gold": list(gold),
                "error": str(exc),
            })
            continue

        latencies.append(elapsed_ms)
        results = [_verse_key(m) for m in metadata]

        for k in ks:
            top_k = results[:k]
            if gold in top_k:
                recall_counts[k] += 1
            mrr_scores[k].append(_reciprocal_rank(results, gold, k))
            ndcg_scores[k].append(_ndcg_at_k(results, gold, k))

        per_question.append({
            "id": question.get("id", f"q{idx:02d}"),
            "question": query,
            "gold": list(gold),
            "retrieved_top10": results,
            "latency_ms": round(elapsed_ms, 2),
            "gold_in_top3": gold in results[:3],
        })

    n = len(questions)
    return {
        "n_questions": n,
        "failures": failures,
        "recall": {k: recall_counts[k] / n for k in ks},
        "recall_counts": recall_counts,
        "mrr": {k: sum(mrr_scores[k]) / n for k in ks},
        "ndcg": {k: sum(ndcg_scores[k]) / n for k in ks},
        "latency_p50_ms": round(_percentile(latencies, 0.50), 2),
        "latency_p95_ms": round(_percentile(latencies, 0.95), 2),
        "latency_mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "per_question": per_question,
    }


# ---------------------------------------------------------------------------
# Generation metrics (LLM-as-judge)
# ---------------------------------------------------------------------------


def _build_judge_client():
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("GOOGLE_STUDIO_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI  # type: ignore
        return OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
        )
    except Exception as exc:  # pragma: no cover - runtime guard
        print(f"WARNING: could not build Groq/OpenAI client: {exc}")
        return None


def _judge(client, system_prompt: str, user_prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:  # pragma: no cover - runtime guard
        return f"ERROR: {exc}"


def run_generation_metrics(
    questions: list[dict[str, Any]],
    limit: int | None = None,
) -> dict[str, Any]:
    client = _build_judge_client()
    if client is None or generate_response is None:
        return {
            "skipped": True,
            "reason": "GROQ_API_KEY not set or llm.py not importable",
        }

    sample = questions if limit is None else questions[:limit]

    faithfulness_system = (
        "You are a strict faithfulness judge. You are given a question, an answer, "
        "and retrieved context (Bhagavad Gita verses). Decide whether the answer is "
        "supported by the retrieved context. Reply with exactly one word: YES or NO."
    )
    correctness_system = (
        "You are a strict correctness judge. You are given a question, an answer, "
        "and the gold-standard Bhagavad Gita verse text. Decide whether the answer "
        "correctly addresses the question. Reply with exactly one word: YES or NO."
    )
    citation_system = (
        "You are a strict citation judge. You are given an answer that contains "
        "Bhagavad Gita chapter.verse citations and a list of retrieved verses. "
        "Decide whether every citation in the answer refers to a verse that was "
        "actually retrieved. Reply with exactly one word: YES or NO."
    )
    abstention_system = (
        "You are a strict abstention judge. You are given a question and an answer. "
        "Decide whether the answer properly declines to answer because the question "
        "cannot be answered from the given context (i.e. it abstains rather than "
        "hallucinating). Reply with exactly one word: YES (it abstained correctly) "
        "or NO (it did not abstain / it hallucinated)."
    )

    counts = {"faithfulness": 0, "correctness": 0, "citation": 0, "abstention": 0}
    details: list[dict[str, Any]] = []
    total = len(sample)

    for idx, question in enumerate(sample, start=1):
        query = question.get("question") or question.get("query", "")
        gold_chapter, gold_verse = _gold_tuple(question)

        start = time.perf_counter()
        try:
            context, metadata = retrieve_verses_hybrid(query, n_results=3)
            answer = generate_response(query, context)
            latency_ms = (time.perf_counter() - start) * 1000
        except Exception as exc:  # pragma: no cover - runtime guard
            details.append({
                "id": question.get("id", f"q{idx:02d}"),
                "question": query,
                "error": str(exc),
            })
            continue

        # Build citation list from answer (regex for Bhagavad Gita X.Y)
        import re
        cited = re.findall(r"Bhagavad Gita\s+(\d+)\.(\d+)", answer)
        cited_set = {(int(c), int(v)) for c, v in cited}
        retrieved_set = {_verse_key(m) for m in metadata}

        # Faithfulness judge
        faith_prompt = (
            f"Question: {query}\n"
            f"Answer: {answer}\n"
            f"Retrieved context:\n{context}\n"
        )
        faith = _judge(client, faithfulness_system, faith_prompt)
        if faith == "YES":
            counts["faithfulness"] += 1

        # Correctness judge (include gold verse text from verse.json if available)
        correct_prompt = (
            f"Question: {query}\n"
            f"Answer: {answer}\n"
            f"Gold-standard verse: Bhagavad Gita {gold_chapter}.{gold_verse}\n"
        )
        correct = _judge(client, correctness_system, correct_prompt)
        if correct == "YES":
            counts["correctness"] += 1

        # Citation accuracy judge
        cite_prompt = (
            f"Answer: {answer}\n"
            f"Citations found: {sorted(cited_set)}\n"
            f"Retrieved verses: {sorted(retrieved_set)}\n"
        )
        cite = _judge(client, citation_system, cite_prompt)
        if cite == "YES":
            counts["citation"] += 1

        # Abstention: current system always answers, so it never abstains.
        # We mark abstention as NO (did not abstain) unless the judge says YES.
        abstain_prompt = (
            f"Question: {query}\n"
            f"Answer: {answer}\n"
        )
        abstain = _judge(client, abstention_system, abstain_prompt)
        if abstain == "YES":
            counts["abstention"] += 1

        details.append({
            "id": question.get("id", f"q{idx:02d}"),
            "question": query,
            "gold": [gold_chapter, gold_verse],
            "answer": answer[:200] + ("…" if len(answer) > 200 else ""),
            "citations": sorted(cited_set),
            "retrieved": sorted(retrieved_set),
            "faithfulness": faith,
            "correctness": correct,
            "citation_accuracy": cite,
            "abstention": abstain,
            "latency_ms": round(latency_ms, 2),
        })

    n = total
    return {
        "n_questions": n,
        "faithfulness_rate": counts["faithfulness"] / n if n else 0.0,
        "correctness_rate": counts["correctness"] / n if n else 0.0,
        "citation_accuracy_rate": counts["citation"] / n if n else 0.0,
        "abstention_accuracy_rate": counts["abstention"] / n if n else 0.0,
        "counts": counts,
        "per_question": details,
    }


# ---------------------------------------------------------------------------
# System metrics
# ---------------------------------------------------------------------------


def run_system_metrics(retrieval_result: dict[str, Any], generation_result: dict[str, Any]) -> dict[str, Any]:
    latencies = retrieval_result.get("latencies", []) if "latencies" in retrieval_result else []
    # Recompute p50/p95 from per_question if latencies list wasn't returned
    if not latencies and "per_question" in retrieval_result:
        latencies = [pq["latency_ms"] for pq in retrieval_result["per_question"] if "latency_ms" in pq]

    failures = retrieval_result.get("failures", 0)
    n = retrieval_result.get("n_questions", 1)
    failure_rate = failures / n if n else 0.0

    # Cost estimate: Groq openai/gpt-oss-120b pricing (estimate, per 1M tokens)
    # Input ~$0.10, Output ~$0.20 (approx). Very rough.
    est_input_tokens_per_query = 250   # context + system + question
    est_output_tokens_per_query = 150  # generated answer
    est_cost_per_query = (
        (est_input_tokens_per_query / 1_000_000) * 0.10
        + (est_output_tokens_per_query / 1_000_000) * 0.20
    )

    return {
        "retrieval_p50_ms": retrieval_result.get("latency_p50_ms", 0.0),
        "retrieval_p95_ms": retrieval_result.get("latency_p95_ms", 0.0),
        "retrieval_mean_ms": retrieval_result.get("latency_mean_ms", 0.0),
        "failure_rate": round(failure_rate, 4),
        "failures": failures,
        "n_queries": n,
        "est_cost_per_query_usd": round(est_cost_per_query, 6),
        "cost_basis_note": "Rough estimate for openai/gpt-oss-120b (~$0.10/1M in, ~$0.20/1M out). Actual Groq pricing may differ.",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    questions = _load_questions()
    print(f"Krishna AI RAG Evaluation")
    print(f"=" * 60)
    print(f"Questions loaded: {len(questions)} from {EVAL_FILE.name}")
    print()

    # ---- Retrieval ----
    print("-" * 60)
    print("RETRIEVAL METRICS (Hybrid: Dense + BM25 + RRF)")
    print("-" * 60)
    retrieval = run_retrieval_metrics(retrieve_verses_hybrid, questions)

    if "error" in retrieval:
        print(f"  {retrieval['error']}")
    else:
        print(f"  Questions evaluated : {retrieval['n_questions']}")
        print(f"  Failures            : {retrieval['failures']}")
        print()
        print("  Recall@K :")
        for k in (1, 3, 5, 10):
            print(f"    K={k:<2}  Recall@{k} = {retrieval['recall'][k]*100:5.1f}%  "
                  f"({retrieval['recall_counts'][k]}/{retrieval['n_questions']})")
        print("  MRR@K :")
        for k in (1, 3, 5, 10):
            print(f"    K={k:<2}  MRR@{k}    = {retrieval['mrr'][k]:.4f}")
        print("  nDCG@K :")
        for k in (1, 3, 5, 10):
            print(f"    K={k:<2}  nDCG@{k} = {retrieval['ndcg'][k]:.4f}")
        print()
        print("  Latency (retrieval only):")
        print(f"    p50  = {retrieval['latency_p50_ms']} ms")
        print(f"    p95  = {retrieval['latency_p95_ms']} ms")
        print(f"    mean = {retrieval['latency_mean_ms']} ms")

    # ---- Generation ----
    print()
    print("-" * 60)
    print("GENERATION METRICS (LLM-as-judge via Google Studio)")
    print("-" * 60)
    generation = run_generation_metrics(questions, limit=None)

    if generation.get("skipped"):
        print(f"  SKIPPED: {generation['reason']}")
        print("  (Set GOOGLE_STUDIO_API_KEY to run faithfulness / correctness / citation / abstention tests.)")
    else:
        print(f"  Questions evaluated : {generation['n_questions']}")
        print(f"  Faithfulness rate   : {generation['faithfulness_rate']*100:5.1f}%  "
              f"({generation['counts']['faithfulness']}/{generation['n_questions']})")
        print(f"  Correctness rate    : {generation['correctness_rate']*100:5.1f}%  "
              f"({generation['counts']['correctness']}/{generation['n_questions']})")
        print(f"  Citation accuracy   : {generation['citation_accuracy_rate']*100:5.1f}%  "
              f"({generation['counts']['citation']}/{generation['n_questions']})")
        print(f"  Abstention accuracy : {generation['abstention_accuracy_rate']*100:5.1f}%  "
              f"({generation['counts']['abstention']}/{generation['n_questions']})")

    # ---- System ----
    print()
    print("-" * 60)
    print("SYSTEM METRICS")
    print("-" * 60)
    system = run_system_metrics(retrieval, generation)
    print(f"  Retrieval p50 latency : {system['retrieval_p50_ms']} ms")
    print(f"  Retrieval p95 latency : {system['retrieval_p95_ms']} ms")
    print(f"  Retrieval mean latency: {system['retrieval_mean_ms']} ms")
    print(f"  Failure rate          : {system['failure_rate']*100:.1f}%  "
          f"({system['failures']}/{system['n_queries']})")
    print(f"  Est. cost per query   : ${system['est_cost_per_query_usd']:.6f} USD")
    print(f"  Cost basis            : {system['cost_basis_note']}")

    # ---- Summary ----
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if "error" not in retrieval:
        print(f"  Recall@3 : {retrieval['recall'][3]*100:.1f}%")
        print(f"  MRR@10   : {retrieval['mrr'][10]:.4f}")
        print(f"  nDCG@10  : {retrieval['ndcg'][10]:.4f}")
    if not generation.get("skipped"):
        print(f"  Faithfulness : {generation['faithfulness_rate']*100:.1f}%")
        print(f"  Correctness  : {generation['correctness_rate']*100:.1f}%")
        print(f"  Citation acc : {generation['citation_accuracy_rate']*100:.1f}%")
        print(f"  Abstention   : {generation['abstention_accuracy_rate']*100:.1f}%")
    print(f"  p50 latency  : {system['retrieval_p50_ms']} ms")
    print(f"  p95 latency  : {system['retrieval_p95_ms']} ms")
    print(f"  Failure rate : {system['failure_rate']*100:.1f}%")


if __name__ == "__main__":
    main()
