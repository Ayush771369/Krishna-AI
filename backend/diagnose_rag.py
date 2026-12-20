"""
RAG Diagnostic Script — Krishna AI backend
===========================================

Covers:
  Task 2: Verify Recall@K implementation
  Task 3: Validate gold annotations against verse.json
  Task 4: Inspect retrieval failures (what was retrieved instead of gold)

Usage:
    cd backend
    python diagnose_rag.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _safe(s: Any) -> str:
    """Convert to string, replacing non-ASCII with ? for safe terminal output."""
    return str(s).encode("ascii", errors="replace").decode("ascii")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag import retrieve_verses  # type: ignore

EVAL_FILE = Path(__file__).resolve().parent / "eval_questions.json"
VERSE_FILE = Path(__file__).resolve().parent / "data" / "verse.json"


def _gold_tuple(question: dict[str, Any]) -> tuple[int, int]:
    gold = question["gold"]
    if isinstance(gold, list) and len(gold) > 0:
        first = gold[0]
        if isinstance(first, list):
            return int(first[0]), int(first[1])
    raise ValueError(f"Unsupported gold format: {gold}")


def _verse_key(meta: dict[str, Any]) -> tuple[int, int]:
    return int(meta["chapter"]), int(meta["verse"])


def load_verse_index() -> dict[tuple[int, int], dict[str, Any]]:
    with open(VERSE_FILE, "r", encoding="utf-8") as f:
        verses = json.load(f)
    index = {}
    for v in verses:
        index[(int(v["chapter_number"]), int(v["verse_number"]))] = v
    return index


def main() -> None:
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    verse_index = load_verse_index()

    print("=" * 70)
    print("RAG DIAGNOSTIC — Recall@K, Gold Validation, Failure Inspection")
    print("=" * 70)
    print()

    # ---------------------------------------------------------------
    # Task 3: Validate gold annotations against verse.json
    # ---------------------------------------------------------------
    print("-" * 70)
    print("TASK 3 — Gold annotation validation")
    print("-" * 70)

    valid_gold = 0
    invalid_gold = []
    for q in questions:
        qid = q.get("id", "?")
        gold = q["gold"]
        try:
            if isinstance(gold, list) and len(gold) > 0:
                first = gold[0]
                if isinstance(first, list):
                    ch, vs = int(first[0]), int(first[1])
                else:
                    ch, vs = int(gold[0]), int(gold[1]) if len(gold) > 1 else (int(gold[0]), 0)
            else:
                ch, vs = int(gold[0]), int(gold[1])
        except Exception as exc:
            invalid_gold.append((qid, str(gold), str(exc)))
            continue

        if (ch, vs) in verse_index:
            valid_gold += 1
        else:
            invalid_gold.append((qid, f"{ch}.{vs}", "chapter.verse not in verse.json"))

    print(f"  Total questions      : {len(questions)}")
    print(f"  Valid gold annotations: {valid_gold}")
    print(f"  Invalid gold annotations: {len(invalid_gold)}")
    if invalid_gold:
        print("  Invalid entries:")
        for qid, gold, reason in invalid_gold:
            print(f"    {qid}: gold={gold} — {reason}")
    print()

    # ---------------------------------------------------------------
    # Task 2: Verify Recall@K implementation
    # Task 4: Inspect retrieval failures
    # ---------------------------------------------------------------
    print("-" * 70)
    print("TASK 2 & 4 — Recall@K verification + failure inspection")
    print("-" * 70)

    ks = [1, 3, 5, 10]
    recall_counts = {k: 0 for k in ks}
    failures: list[dict[str, Any]] = []

    for idx, q in enumerate(questions, start=1):
        qid = q.get("id", f"q{idx:02d}")
        query = q.get("question") or q.get("query", "")
        gold = _gold_tuple(q)

        context, metadata = retrieve_verses(query, n_results=10)
        results = [_verse_key(m) for m in metadata]

        for k in ks:
            if gold in results[:k]:
                recall_counts[k] += 1

        if gold not in results:
            # Gold not retrieved at all in top-10
            failures.append({
                "id": qid,
                "question": query,
                "gold": list(gold),
                "gold_text": verse_index.get(gold, {}).get("text", "N/A")[:100],
                "retrieved_top10": results,
                "retrieved_texts": [
                    verse_index.get(r, {}).get("text", "N/A")[:80] for r in results
                ],
            })
        elif gold not in results[:3]:
            # Gold retrieved but not in top-3 (default n_results)
            failures.append({
                "id": qid,
                "question": query,
                "gold": list(gold),
                "gold_text": verse_index.get(gold, {}).get("text", "N/A")[:100],
                "retrieved_top10": results,
                "gold_rank": results.index(gold) + 1,
                "retrieved_texts": [
                    verse_index.get(r, {}).get("text", "N/A")[:80] for r in results[:3]
                ],
            })

    n = len(questions)
    print(f"  Questions evaluated : {n}")
    for k in ks:
        print(f"  Recall@{k:<2} = {recall_counts[k]}/{n} = {recall_counts[k]/n*100:5.1f}%")
    print()

    # Summary of failure types
    not_retrieved = [f for f in failures if "gold_rank" not in f]
    low_rank = [f for f in failures if "gold_rank" in f]
    print(f"  Total failures (gold not in top-3) : {len(failures)}")
    print(f"    - Gold not in top-10 at all     : {len(not_retrieved)}")
    print(f"    - Gold retrieved but rank > 3   : {len(low_rank)}")
    print()

    # Show details of first 8 failures
    print("  Failure details (first 8):")
    print("  " + "-" * 66)
    for f in failures[:8]:
        print(f"    [{f['id']}] {_safe(f['question'])}")
        print(f"      Gold        : {f['gold'][0]}.{f['gold'][1]} — {_safe(f.get('gold_text', 'N/A'))[:80]}")
        if "gold_rank" in f:
            print(f"      Gold rank   : {f['gold_rank']} (retrieved, but below top-3)")
        else:
            print(f"      Gold rank   : NOT RETRIEVED in top-10")
        print(f"      Top-3 retrieved:")
        for i, (r, t) in enumerate(zip(f["retrieved_top10"][:3], f["retrieved_texts"][:3]), start=1):
            marker = " <-- GOLD" if r == f["gold"] else ""
            print(f"        {i}. {r[0]}.{r[1]} — {_safe(t)[:70]}{marker}")
        print()

    # Save detailed failures to JSON for further analysis
    output = {
        "n_questions": n,
        "recall_counts": recall_counts,
        "recall": {k: recall_counts[k] / n for k in ks},
        "failures": failures,
    }
    out_path = Path(__file__).resolve().parent / "retrieval_failures.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"  Detailed failures saved to: {out_path}")


if __name__ == "__main__":
    main()
