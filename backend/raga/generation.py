"""Generation assessment for RAGA.

Runs generate_response over retrieved context and scores each answer with the
LLM judge (faithfulness, relevance, citation grounding, abstention). Resilient
to retrieval/generation failures so the suite stays runnable offline.
"""

from __future__ import annotations

import re
from typing import Any


def _extract_citations(answer: str) -> list[tuple[int, int]]:
    """Extract Bhagavad Gita X.Y citations from an answer string."""
    pattern = re.compile(r"Bhagavad Gita\s+(\d+)\s*\.\s*(\d+)", re.IGNORECASE)
    citations = []
    for chapter, verse in pattern.findall(answer):
        citation = (int(chapter), int(verse))
        if citation not in citations:
            citations.append(citation)
    return citations


def _gold_from_question(question: dict[str, Any]) -> tuple[int, int] | None:
    gold = question.get("gold")
    if isinstance(gold, list) and len(gold) > 0:
        first = gold[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            return int(first[0]), int(first[1])
    return None


def evaluate_generation(
    judge: Any,
    questions: list[dict[str, Any]],
    limit: int | None = None,
    retrieve_fn=None,
    generate_fn=None,
) -> dict[str, Any]:
    """Assess generated answers across questions.

    Returns a dict with n_questions, faithfulness_rate, relevance_rate,
    citation_grounding_rate, and per_question records.
    """
    sample = questions if limit is None else questions[:limit]

    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    citation_scores: list[float] = []

    per_question: list[dict[str, Any]] = []

    for question in sample:
        qid = question.get("id")
        query = question.get("question") or question.get("query", "")
        gold = _gold_from_question(question)

        # --- retrieval ---
        context = ""
        metadatas: list[dict[str, Any]] = []
        retrieved_verses: list[tuple[int, int]] = []
        try:
            if retrieve_fn is not None:
                context, metadatas = retrieve_fn(query, n_results=3)
                retrieved_verses = [
                    (int(m["chapter"]), int(m["verse"])) for m in metadatas
                ]
        except Exception:
            context = ""
            metadatas = []
            retrieved_verses = []

        # --- generation ---
        answer = ""
        try:
            if generate_fn is not None:
                answer = generate_fn(query, context, metadatas)
        except Exception:
            answer = ""

        # --- judge ---
        faith = judge.judge_faithfulness(query, context, answer)
        rel = judge.judge_relevance(query, context, answer)
        citations = _extract_citations(answer)
        retrieved_top10 = retrieved_verses[:10]
        grounded = [
            c for c in citations if c in retrieved_top10
        ]
        cite = judge.judge_citation(answer, citations, retrieved_verses)
        abst = judge.judge_abstention(query, answer)

        f_score = faith.get("score")
        r_score = rel.get("score")
        c_score = cite.get("score")

        if f_score is not None:
            faithfulness_scores.append(float(f_score))
        if r_score is not None:
            relevance_scores.append(float(r_score))
        if c_score is not None:
            citation_scores.append(float(c_score))

        gold_top3 = gold in retrieved_verses[:3] if gold is not None else False
        gold_top5 = gold in retrieved_verses[:5] if gold is not None else False
        gold_top10 = gold in retrieved_verses[:10] if gold is not None else False

        per_question.append(
            {
                "id": qid,
                "question": query,
                "gold_verse": list(gold) if gold else None,
                "answer": answer,
                "citations": [list(c) for c in citations],
                "grounded_citations": [list(c) for c in grounded],
                "citation_grounding": (
                    round(len(grounded) / len(citations), 4) if citations else None
                ),
                "gold_verse_retrieved_top3": gold_top3,
                "gold_verse_retrieved_top5": gold_top5,
                "gold_verse_retrieved_top10": gold_top10,
                "faithfulness": f_score,
                "answer_relevance": r_score,
                "faithfulness_reason": faith.get("reason", ""),
                "relevance_reason": rel.get("reason", ""),
            }
        )

    n = len(per_question)
    faithfulness_rate = (
        sum(faithfulness_scores) / len(faithfulness_scores) / 5.0
        if faithfulness_scores
        else 0.0
    )
    relevance_rate = (
        sum(relevance_scores) / len(relevance_scores) / 5.0
        if relevance_scores
        else 0.0
    )
    citation_grounding_rate = (
        sum(citation_scores) / len(citation_scores) if citation_scores else 0.0
    )

    return {
        "n_questions": n,
        "faithfulness_rate": round(faithfulness_rate, 4),
        "relevance_rate": round(relevance_rate, 4),
        "citation_grounding_rate": round(citation_grounding_rate, 4),
        "per_question": per_question,
    }
