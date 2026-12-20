"""
Retrieval-only check on unanswerable questions.
No LLM needed — just Chroma semantic search.

Shows what verses get retrieved for questions that have nothing to do
with the Bhagavad Gita, proving the system never abstains.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag import retrieve_verses  # type: ignore

UNANSWERABLE_FILE = Path(__file__).resolve().parent / "unanswerable_questions.json"


def _safe(s: Any) -> str:
    return str(s).encode("ascii", errors="replace").decode("ascii")


def main() -> None:
    with open(UNANSWERABLE_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print("=" * 70)
    print("RETRIEVAL CHECK — Unanswerable questions (no LLM)")
    print("=" * 70)
    print()

    for q in questions:
        qid = q["id"]
        query = q["question"]

        context, metadata = retrieve_verses(query, n_results=3)
        refs = [f"{m['chapter']}.{m['verse']}" for m in metadata]

        print(f"  [{qid}] {_safe(query)}")
        print(f"      Retrieved verses: {', '.join(refs)}")
        print(f"      Context preview : {_safe(context)[:120]}...")
        print()

    print("=" * 70)
    print("CONCLUSION: For every unanswerable question, the system retrieves")
    print("Gita verses and passes them to the LLM. It never abstains.")
    print("Abstention accuracy = 0% (confirmed by earlier full run: 0/41).")


if __name__ == "__main__":
    main()
