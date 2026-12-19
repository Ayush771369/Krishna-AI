import json
import time
import statistics

import chromadb
from sentence_transformers import CrossEncoder


# ============================================================
# CONFIG
# ============================================================

DB_PATH = "./db"
COLLECTION_NAME = "gita"
QUESTIONS_FILE = "eval_questions.json"

# Existing dense retriever gives us these candidates
CANDIDATE_K = 50

# CrossEncoder reranks the 50 candidates
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

EVAL_DEPTHS = [3, 5, 10, 20, 50]


# ============================================================
# HELPERS
# ============================================================

def normalize_verse(value):
    """
    Convert:
        [2, 47]
        [2, "47"]
        {"chapter": 2, "verse": 47}

    into:
        (2, 47)
    """

    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])

    if isinstance(value, dict):
        return int(value["chapter"]), int(value["verse"])

    raise ValueError(f"Unsupported verse format: {value}")


def get_gold_verse(question):
    gold = question["gold"]

    if isinstance(gold, list) and len(gold) > 0:
        return normalize_verse(gold[0])

    return normalize_verse(gold)


def get_query_text(question):
    if "question" in question:
        return question["question"]

    if "query" in question:
        return question["query"]

    raise KeyError(
        "Question object must contain 'question' or 'query'"
    )


def metadata_to_verse(metadata):
    return (
        int(metadata["chapter"]),
        int(metadata["verse"])
    )


def reciprocal_rank(results, gold, k):
    for rank, verse in enumerate(results[:k], start=1):
        if verse == gold:
            return 1.0 / rank

    return 0.0


def percentile(values, p):
    """
    Simple percentile calculation.
    """

    values = sorted(values)

    if not values:
        return 0.0

    index = int(p * len(values))

    index = min(
        index,
        len(values) - 1
    )

    return values[index]


# ============================================================
# START
# ============================================================

print("=" * 68)
print("KRISHNA AI — DENSE RETRIEVAL + CROSS-ENCODER RERANKER")
print("=" * 68)


# ============================================================
# LOAD CHROMA
# ============================================================

print("\nConnecting to Chroma...")

client = chromadb.PersistentClient(
    path=DB_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print(
    f"Collection size      : "
    f"{collection.count()}"
)

print(
    f"Candidate pool       : "
    f"Top-{CANDIDATE_K}"
)

print(
    f"Reranker             : "
    f"{RERANK_MODEL}"
)


# ============================================================
# LOAD RERANKER
# ============================================================

print("\nLoading CrossEncoder...")

reranker = CrossEncoder(
    RERANK_MODEL
)

print("Reranker loaded.")


# ============================================================
# LOAD QUESTIONS
# ============================================================

with open(
    QUESTIONS_FILE,
    "r",
    encoding="utf-8"
) as f:

    questions = json.load(f)


print(
    f"Test queries         : "
    f"{len(questions)}"
)


# ============================================================
# METRIC STORAGE
# ============================================================

num_questions = len(questions)

recall_counts = {
    k: 0
    for k in EVAL_DEPTHS
}

mrr_scores = {
    k: []
    for k in EVAL_DEPTHS
}

dense_latencies = []
rerank_latencies = []
total_latencies = []

all_results = []


# ============================================================
# BENCHMARK
# ============================================================

print("\nRunning reranking benchmark...\n")


for idx, question in enumerate(
    questions,
    start=1
):

    query = get_query_text(question)

    gold = get_gold_verse(question)


    # ========================================================
    # STAGE 1 — DENSE RETRIEVAL
    # ========================================================

    dense_start = time.perf_counter()

    dense_results = collection.query(
        query_texts=[query],
        n_results=CANDIDATE_K,
        include=[
            "documents",
            "metadatas"
        ]
    )

    dense_elapsed = (
        time.perf_counter() - dense_start
    ) * 1000


    documents = dense_results[
        "documents"
    ][0]

    metadatas = dense_results[
        "metadatas"
    ][0]


    # ========================================================
    # REMOVE DUPLICATES
    # ========================================================

    candidates = []

    seen = set()

    for document, metadata in zip(
        documents,
        metadatas
    ):

        verse = metadata_to_verse(
            metadata
        )

        if verse in seen:
            continue

        seen.add(verse)

        candidates.append(
            {
                "verse": verse,
                "text": document
            }
        )


    # ========================================================
    # STAGE 2 — CROSS ENCODER RERANKING
    # ========================================================

    pairs = [
        (
            query,
            candidate["text"]
        )
        for candidate in candidates
    ]


    rerank_start = time.perf_counter()

    scores = reranker.predict(
        pairs,
        batch_size=32,
        show_progress_bar=False
    )

    rerank_elapsed = (
        time.perf_counter() - rerank_start
    ) * 1000


    # ========================================================
    # SORT BY CROSS-ENCODER SCORE
    # ========================================================

    ranked_candidates = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )


    reranked_verses = [
        candidate["verse"]
        for candidate, score
        in ranked_candidates
    ]


    total_elapsed = (
        dense_elapsed +
        rerank_elapsed
    )


    dense_latencies.append(
        dense_elapsed
    )

    rerank_latencies.append(
        rerank_elapsed
    )

    total_latencies.append(
        total_elapsed
    )


    # ========================================================
    # METRICS
    # ========================================================

    for k in EVAL_DEPTHS:

        top_k = reranked_verses[:k]

        if gold in top_k:
            recall_counts[k] += 1

        mrr = reciprocal_rank(
            reranked_verses,
            gold,
            k
        )

        mrr_scores[k].append(mrr)


    # ========================================================
    # SAVE RESULT
    # ========================================================

    all_results.append(
        {
            "id": question.get(
                "id",
                f"q{idx:02d}"
            ),

            "question": query,

            "gold": gold,

            "reranked": reranked_verses,

            "dense_latency_ms":
                dense_elapsed,

            "rerank_latency_ms":
                rerank_elapsed,

            "total_latency_ms":
                total_elapsed
        }
    )


# ============================================================
# AGGREGATE METRICS
# ============================================================

recall = {
    k:
        recall_counts[k] /
        num_questions
    for k in EVAL_DEPTHS
}


mrr = {
    k:
        sum(mrr_scores[k]) /
        num_questions
    for k in EVAL_DEPTHS
}


# ============================================================
# LATENCY
# ============================================================

avg_dense = statistics.mean(
    dense_latencies
)

avg_rerank = statistics.mean(
    rerank_latencies
)

avg_total = statistics.mean(
    total_latencies
)


dense_p50 = percentile(
    dense_latencies,
    0.50
)

dense_p95 = percentile(
    dense_latencies,
    0.95
)


rerank_p50 = percentile(
    rerank_latencies,
    0.50
)

rerank_p95 = percentile(
    rerank_latencies,
    0.95
)


total_p50 = percentile(
    total_latencies,
    0.50
)

total_p95 = percentile(
    total_latencies,
    0.95
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 68)
print("RERANKED RESULTS")
print("-" * 68)


for k in EVAL_DEPTHS:

    hits = recall_counts[k]

    print(
        f"Recall@{k:<2}             : "
        f"{recall[k] * 100:6.2f}% "
        f"({hits}/{num_questions})"
    )

    print(
        f"MRR@{k:<2}                : "
        f"{mrr[k]:.4f}"
    )


# ============================================================
# LATENCY RESULTS
# ============================================================

print("\n" + "=" * 68)
print("LATENCY")
print("-" * 68)

print(
    f"Dense retrieval avg    : "
    f"{avg_dense:.2f} ms"
)

print(
    f"Reranking avg          : "
    f"{avg_rerank:.2f} ms"
)

print(
    f"Total pipeline avg     : "
    f"{avg_total:.2f} ms"
)

print()

print(
    f"Dense retrieval P50    : "
    f"{dense_p50:.2f} ms"
)

print(
    f"Dense retrieval P95    : "
    f"{dense_p95:.2f} ms"
)

print()

print(
    f"Reranking P50          : "
    f"{rerank_p50:.2f} ms"
)

print(
    f"Reranking P95          : "
    f"{rerank_p95:.2f} ms"
)

print()

print(
    f"Total pipeline P50     : "
    f"{total_p50:.2f} ms"
)

print(
    f"Total pipeline P95     : "
    f"{total_p95:.2f} ms"
)


# ============================================================
# MISSED QUERIES AFTER RERANKING
# ============================================================

print("\n" + "=" * 68)
print("MISSED QUERIES AFTER RERANKING")
print("=" * 68)


missed = []

for result in all_results:

    gold = result["gold"]

    reranked = result["reranked"]

    if gold not in reranked[:CANDIDATE_K]:

        missed.append(result)


if not missed:

    print(
        "\nEvery gold verse was present in "
        f"the top-{CANDIDATE_K} candidate pool."
    )

else:

    for result in missed:

        print()

        print(
            f"{result['id']}: "
            f"{result['question']}"
        )

        print(
            f"  Gold      : "
            f"{list(result['gold'])}"
        )

        print(
            f"  Retrieved : "
            f"{[list(v) for v in result['reranked']]}"
        )


# ============================================================
# FINAL DIAGNOSIS
# ============================================================

print("\n" + "=" * 68)
print("DIAGNOSIS")
print("=" * 68)

print()

print(
    f"Candidate Recall@50 : "
    f"{85.37:.2f}%"
)

print(
    f"Reranked Recall@3    : "
    f"{recall[3] * 100:.2f}%"
)

print(
    f"Reranked Recall@5    : "
    f"{recall[5] * 100:.2f}%"
)

print(
    f"Reranked Recall@10   : "
    f"{recall[10] * 100:.2f}%"
)

print()

if recall[3] > 0.439:
    print(
        "Reranker IMPROVED Recall@3."
    )
else:
    print(
        "Reranker did NOT improve Recall@3."
    )


if mrr[10] > 0.3825:
    print(
        "Reranker IMPROVED MRR@10."
    )
else:
    print(
        "Reranker did NOT improve MRR@10."
    )


print("\n" + "=" * 68)
print("END")
print("=" * 68)