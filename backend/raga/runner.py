"""End-to-end RAGA runner.

Orchestrates retrieval + generation assessment across the benchmark questions
and emits a single combined result dict (retrieval, generation, system).
Production code (rag.py, llm.py, app.py) is not modified.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from .generation import evaluate_generation
from .metrics import evaluate_retrieval

BACKEND_DIR = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = BACKEND_DIR / "eval_questions.json"


def _load_questions(limit: int | None = None) -> list[dict[str, Any]]:
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    return questions if limit is None else questions[:limit]


def _default_generate_fn():
    try:
        from llm import generate_response  # type: ignore

        return generate_response
    except Exception:
        return None


def run_raga(
    retrieve_fn: Any = None,
    limit: int | None = None,
    judge: Any = True,
) -> dict[str, Any]:
    """Run the full RAGA assessment.

    Args:
        retrieve_fn: retrieval function (query, n_results) -> (context, metadatas).
            None skips retrieval metrics.
        limit: max number of questions to evaluate.
        judge: a JudgeClient instance, or a callable returning one, or True to
            build a default JudgeClient. None/Falsy skips generation judging.

    Returns:
        dict with keys "retrieval", "generation", "system".
    """
    questions = _load_questions(limit=limit)

    # ---- retrieval ----
    retrieval: dict[str, Any] = {}
    if retrieve_fn is not None:
        start = time.perf_counter()
        retrieval = evaluate_retrieval(retrieve_fn, questions)
        retrieval["wall_time_ms"] = round(
            (time.perf_counter() - start) * 1000, 2
        )

    # ---- generation ----
    generation: dict[str, Any] = {}
    if judge is not None and judge is not False:
        if judge is True:
            from .judge import JudgeClient

            judge_client = JudgeClient()
        elif callable(judge):
            judge_client = judge()
        else:
            judge_client = judge
        generate_fn = _default_generate_fn()
        start = time.perf_counter()
        generation = evaluate_generation(
            judge_client,
            questions,
            limit=limit,
            retrieve_fn=retrieve_fn,
            generate_fn=generate_fn,
        )
        generation["wall_time_ms"] = round(
            (time.perf_counter() - start) * 1000, 2
        )

    # ---- system ----
    retrieval_latencies = [
        pq.get("latency_ms", 0.0)
        for pq in retrieval.get("per_question", [])
        if "latency_ms" in pq
    ]
    generation_latencies = [
        pq.get("latency_ms", 0.0)
        for pq in generation.get("per_question", [])
        if "latency_ms" in pq
    ]
    all_latencies = retrieval_latencies or generation_latencies

    failures = retrieval.get("failures", 0)
    n = retrieval.get("n_questions", generation.get("n_questions", 1))

    system = {
        "retrieval_p50_ms": round(_percentile(retrieval_latencies, 0.50), 2)
        if retrieval_latencies
        else 0.0,
        "retrieval_p95_ms": round(_percentile(retrieval_latencies, 0.95), 2)
        if retrieval_latencies
        else 0.0,
        "generation_p50_ms": round(_percentile(generation_latencies, 0.50), 2)
        if generation_latencies
        else 0.0,
        "generation_p95_ms": round(_percentile(generation_latencies, 0.95), 2)
        if generation_latencies
        else 0.0,
        "failure_rate": round(failures / n, 4) if n else 0.0,
        "failures": failures,
        "n_queries": n,
    }

    return {
        "retrieval": retrieval,
        "generation": generation,
        "system": system,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = int(p * len(s))
    idx = min(idx, len(s) - 1)
    return s[idx]
