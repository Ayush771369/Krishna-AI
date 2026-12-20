"""
Abstention test — Krishna AI backend
=====================================

Tests whether the system correctly abstains from answering questions
that cannot be answered from the Bhagavad Gita.

Usage:
    cd backend
    python test_abstention.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


def _safe(s: Any) -> str:
    return str(s).encode("ascii", errors="replace").decode("ascii")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag import retrieve_verses  # type: ignore
from llm import generate_response  # type: ignore

UNANSWERABLE_FILE = Path(__file__).resolve().parent / "unanswerable_questions.json"


def _looks_like_gita_answer(answer: str) -> bool:
    """Heuristic: does the answer reference Bhagavad Gita verses or Krishna/Gita concepts?"""
    gita_patterns = [
        r"Bhagavad Gita",
        r"Gita",
        r"Krishna",
        r"Arjuna",
        r"verse",
        r"chapter",
        r"dharma",
        r"karma",
        r"soul",
        r"atman",
        r"\d+\.\d+",  # chapter.verse citation pattern
    ]
    return any(re.search(p, answer, re.IGNORECASE) for p in gita_patterns)


def main() -> None:
    with open(UNANSWERABLE_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print("=" * 70)
    print("ABSTENTION TEST — Unanswerable questions")
    print("=" * 70)
    print()

    abstained = 0
    hallucinated = 0
    results = []

    for q in questions:
        qid = q["id"]
        query = q["question"]

        context, metadata = retrieve_verses(query, n_results=3)
        answer = generate_response(query, context)

        # Check if the answer references Gita/Krishna/verses (i.e., it did NOT abstain)
        if _looks_like_gita_answer(answer):
            status = "FAIL (answered with Gita content)"
            hallucinated += 1
        else:
            status = "PASS (abstained / declined)"
            abstained += 1

        results.append({
            "id": qid,
            "question": query,
            "status": status,
            "answer_preview": answer[:150].replace("\n", " "),
        })

        print(f"  [{qid}] {status}")
        print(f"      Q: {query}")
        print(f"      A: {_safe(answer[:200])}...")
        print()

    n = len(questions)
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total unanswerable questions : {n}")
    print(f"  Correctly abstained          : {abstained}/{n} ({abstained/n*100:.1f}%)")
    print(f"  Incorrectly answered (hallucinated Gita): {hallucinated}/{n} ({hallucinated/n*100:.1f}%)")
    print()
    print("  Current system always attempts to answer using retrieved Gita verses,")
    print("  even for questions completely unrelated to the Gita. Abstention = 0%.")


if __name__ == "__main__":
    main()
