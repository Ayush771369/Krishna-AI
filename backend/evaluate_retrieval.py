"""
Krishna AI — Retrieval Benchmark

Run this file from anywhere:
    python evaluate_retrieval.py

Recommended location:
    backend/evaluate_retrieval.py

It evaluates the existing ChromaDB retriever without calling the LLM.
Metrics:
    - Recall@3 / Hit Rate@3
    - MRR@3
    - Average retrieval latency
    - P50 retrieval latency
    - P95 retrieval latency

The gold labels are chapter/verse pairs. Because your ChromaDB contains
multiple English translations for the same verse, a result is considered
relevant when its metadata chapter+verse matches the gold verse.
"""

import json
import statistics
import time
from pathlib import Path

import chromadb #type : ignore
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction 


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "db"
QUESTIONS_PATH = BASE_DIR / "eval_questions.json"
TOP_K = 3
WARMUP_QUERIES = 3


def load_questions():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_collection():
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=str(DB_PATH))

    collection = client.get_collection(
        name="gita",
        embedding_function=embedding_function,
    )

    return collection


def is_relevant(metadata, gold_refs):
    if not metadata:
        return False

    pair = (
        int(metadata["chapter"]),
        int(metadata["verse"]),
    )

    return pair in {tuple(x) for x in gold_refs}


def reciprocal_rank(metadatas, gold_refs):
    for rank, metadata in enumerate(metadatas, start=1):
        if is_relevant(metadata, gold_refs):
            return 1.0 / rank
    return 0.0


def percentile(values, p):
    if not values:
        return 0.0

    values = sorted(values)
    index = (len(values) - 1) * (p / 100)
    lower = int(index)
    upper = min(lower + 1, len(values))
    fraction = index - lower

    return values[lower] + (values[upper] - values[lower]) * fraction


def main():
    questions = load_questions()
    collection = build_collection()

    print("=" * 60)
    print("KRISHNA AI — RETRIEVAL BENCHMARK")
    print("=" * 60)
    print(f"Collection size : {collection.count():,}")
    print(f"Test queries     : {len(questions)}")
    print(f"Top-K            : {TOP_K}")
    print()

    # Warm up embedding/model/cache before measuring latency.
    for row in questions[:WARMUP_QUERIES]:
        collection.query(
            query_texts=[row["question"]],
            n_results=TOP_K,
        )

    latencies_ms = []
    hits = 0
    reciprocal_ranks = []
    failures = []

    for row in questions:
        start = time.perf_counter()

        results = collection.query(
            query_texts=[row["question"]],
            n_results=TOP_K,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)

        metadatas = results["metadatas"][0]

        hit = any(
            is_relevant(metadata, row["gold"])
            for metadata in metadatas
        )

        if hit:
            hits += 1
        else:
            failures.append({
                "id": row["id"],
                "question": row["question"],
                "gold": row["gold"],
                "retrieved": [
                    [
                        int(m["chapter"]),
                        int(m["verse"]),
                    ]
                    for m in metadatas
                ],
            })

        reciprocal_ranks.append(
            reciprocal_rank(metadatas, row["gold"])
        )

    recall_at_3 = hits / len(questions)
    mrr_at_3 = statistics.mean(reciprocal_ranks)

    avg_latency = statistics.mean(latencies_ms)
    p50_latency = percentile(latencies_ms, 50)
    p95_latency = percentile(latencies_ms, 95)

    print("RESULTS")
    print("-" * 60)
    print(f"Recall@3          : {recall_at_3 * 100:.2f}%")
    print(f"MRR@3             : {mrr_at_3:.4f}")
    print(f"Average latency   : {avg_latency:.2f} ms")
    print(f"P50 latency       : {p50_latency:.2f} ms")
    print(f"P95 latency       : {p95_latency:.2f} ms")
    print(f"Successful queries: {hits}/{len(questions)}")
    print()

    if failures:
        print("MISSED QUERIES")
        print("-" * 60)

        for item in failures:
            print(f"{item['id']}: {item['question']}")
            print(f"  Gold      : {item['gold']}")
            print(f"  Retrieved : {item['retrieved']}")
            print()

    print("=" * 60)


if __name__ == "__main__":
    main()
