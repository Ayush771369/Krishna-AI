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

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L2-v2"

# We will test these candidate pool sizes
CANDIDATE_KS = [10, 20, 30, 50]

# Final ranking metrics
EVAL_DEPTHS = [3, 5, 10]


# ============================================================
# HELPERS
# ============================================================

def normalize_verse(value):

    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])

    if isinstance(value, dict):
        return (
            int(value["chapter"]),
            int(value["verse"])
        )

    raise ValueError(
        f"Unsupported verse format: {value}"
    )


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
        "Question must contain 'question' or 'query'"
    )


def metadata_to_verse(metadata):

    return (
        int(metadata["chapter"]),
        int(metadata["verse"])
    )


def reciprocal_rank(results, gold, k):

    for rank, verse in enumerate(
        results[:k],
        start=1
    ):

        if verse == gold:
            return 1.0 / rank

    return 0.0


def percentile(values, p):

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

print("=" * 72)
print("KRISHNA AI — RERANKER CANDIDATE-K BENCHMARK")
print("=" * 72)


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
    f"Collection size      : {collection.count()}"
)


# ============================================================
# LOAD RERANKER
# ============================================================

print("\nLoading CrossEncoder...")

reranker = CrossEncoder(
    RERANK_MODEL
)

print(
    f"Reranker             : {RERANK_MODEL}"
)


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
    f"Test queries         : {len(questions)}"
)

print(
    f"Candidate K values   : {CANDIDATE_KS}"
)

print(
    f"Evaluation depths    : {EVAL_DEPTHS}"
)


# ============================================================
# FIRST STAGE
#
# Retrieve maximum 50 candidates ONCE per query.
#
# This makes the K comparison fair:
#
# Dense top-10
# Dense top-20
# Dense top-30
# Dense top-50
#
# all come from exactly the same initial ranking.
# ============================================================

MAX_K = max(CANDIDATE_KS)


print(
    f"\nRunning dense retrieval with "
    f"top-{MAX_K} candidates..."
)


query_data = []

dense_latencies = []


for idx, question in enumerate(
    questions,
    start=1
):

    query = get_query_text(question)

    gold = get_gold_verse(question)


    start = time.perf_counter()

    result = collection.query(
        query_texts=[query],
        n_results=MAX_K,
        include=[
            "documents",
            "metadatas"
        ]
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    dense_latencies.append(
        elapsed
    )


    documents = result[
        "documents"
    ][0]

    metadatas = result[
        "metadatas"
    ][0]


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


    query_data.append(
        {
            "id": question.get(
                "id",
                f"q{idx:02d}"
            ),

            "query": query,

            "gold": gold,

            "candidates": candidates
        }
    )


# ============================================================
# RERANK EACH CANDIDATE SIZE
# ============================================================

benchmark_results = {}


for candidate_k in CANDIDATE_KS:

    print("\n")
    print("=" * 72)
    print(
        f"TESTING CANDIDATE K = {candidate_k}"
    )
    print("=" * 72)


    recall_counts = {
        k: 0
        for k in EVAL_DEPTHS
    }


    mrr_scores = {
        k: []
        for k in EVAL_DEPTHS
    }


    rerank_latencies = []

    total_latencies = []


    for item in query_data:

        query = item["query"]

        gold = item["gold"]

        candidates = item[
            "candidates"
        ][:candidate_k]


        pairs = [
            (
                query,
                candidate["text"]
            )

            for candidate in candidates
        ]


        # ----------------------------------------------------
        # RERANK
        # ----------------------------------------------------

        start = time.perf_counter()

        scores = reranker.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False
        )

        rerank_elapsed = (
            time.perf_counter() - start
        ) * 1000


        rerank_latencies.append(
            rerank_elapsed
        )


        # ----------------------------------------------------
        # SORT
        # ----------------------------------------------------

        ranked = sorted(
            zip(
                candidates,
                scores
            ),

            key=lambda x: float(x[1]),

            reverse=True
        )


        ranked_verses = [
            candidate["verse"]

            for candidate, score
            in ranked
        ]


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        for k in EVAL_DEPTHS:

            top_k = ranked_verses[:k]


            if gold in top_k:

                recall_counts[k] += 1


            mrr = reciprocal_rank(
                ranked_verses,
                gold,
                k
            )


            mrr_scores[k].append(
                mrr
            )


        # ----------------------------------------------------
        # TOTAL LATENCY
        # ----------------------------------------------------

        # Dense latency for this query
        # is not stored individually, so use average dense
        # latency later for aggregate comparison.
        #
        # The reranking latency is the variable component
        # we care about in this experiment.


    # ========================================================
    # AGGREGATE
    # ========================================================

    num_questions = len(
        query_data
    )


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


    rerank_avg = statistics.mean(
        rerank_latencies
    )

    rerank_p50 = percentile(
        rerank_latencies,
        0.50
    )

    rerank_p95 = percentile(
        rerank_latencies,
        0.95
    )


    benchmark_results[
        candidate_k
    ] = {
        "recall": recall,
        "mrr": mrr,
        "rerank_avg": rerank_avg,
        "rerank_p50": rerank_p50,
        "rerank_p95": rerank_p95
    }


    # ========================================================
    # PRINT INDIVIDUAL RESULT
    # ========================================================

    print()

    for k in EVAL_DEPTHS:

        print(
            f"Recall@{k:<2} : "
            f"{recall[k] * 100:6.2f}% "
            f"({recall_counts[k]}/{num_questions})"
        )

        print(
            f"MRR@{k:<2}    : "
            f"{mrr[k]:.4f}"
        )


    print()

    print(
        f"Rerank avg   : "
        f"{rerank_avg:.2f} ms"
    )

    print(
        f"Rerank P50   : "
        f"{rerank_p50:.2f} ms"
    )

    print(
        f"Rerank P95   : "
        f"{rerank_p95:.2f} ms"
    )


# ============================================================
# FINAL COMPARISON TABLE
# ============================================================

print("\n")
print("=" * 72)
print("FINAL COMPARISON")
print("=" * 72)

print()

print(
    f"{'K':<8}"
    f"{'Recall@3':<14}"
    f"{'Recall@5':<14}"
    f"{'Recall@10':<15}"
    f"{'MRR@10':<12}"
    f"{'P50 ms':<12}"
    f"{'P95 ms':<12}"
)

print("-" * 72)


for candidate_k in CANDIDATE_KS:

    result = benchmark_results[
        candidate_k
    ]

    print(
        f"{candidate_k:<8}"
        f"{result['recall'][3] * 100:>6.2f}%"
        f"{'':<7}"
        f"{result['recall'][5] * 100:>6.2f}%"
        f"{'':<7}"
        f"{result['recall'][10] * 100:>6.2f}%"
        f"{'':<8}"
        f"{result['mrr'][10]:>7.4f}"
        f"{'':<5}"
        f"{result['rerank_p50']:>8.2f}"
        f"{'':<3}"
        f"{result['rerank_p95']:>8.2f}"
    )


# ============================================================
# BASELINE
# ============================================================

print("\n")
print("=" * 72)
print("DENSE-ONLY BASELINE")
print("=" * 72)

print()

print(
    "Recall@3   : 43.90%"
)

print(
    "Recall@5   : 48.78%"
)

print(
    "Recall@10  : 60.98%"
)

print(
    "MRR@10     : 0.3825"
)

print(
    "Dense P50  : "
    f"{percentile(dense_latencies, 0.50):.2f} ms"
)

print(
    "Dense P95  : "
    f"{percentile(dense_latencies, 0.95):.2f} ms"
)


# ============================================================
# BEST K
# ============================================================

print("\n")
print("=" * 72)
print("BEST CANDIDATE SIZE")
print("=" * 72)

print()

best_k = max(
    CANDIDATE_KS,

    key=lambda k:
        benchmark_results[k]["mrr"][10]
)

best = benchmark_results[
    best_k
]

print(
    f"Best K by MRR@10 : {best_k}"
)

print(
    f"Recall@3         : "
    f"{best['recall'][3] * 100:.2f}%"
)

print(
    f"Recall@5         : "
    f"{best['recall'][5] * 100:.2f}%"
)

print(
    f"Recall@10        : "
    f"{best['recall'][10] * 100:.2f}%"
)

print(
    f"MRR@10           : "
    f"{best['mrr'][10]:.4f}"
)

print(
    f"Rerank P50       : "
    f"{best['rerank_p50']:.2f} ms"
)

print(
    f"Rerank P95       : "
    f"{best['rerank_p95']:.2f} ms"
)


# ============================================================
# END
# ============================================================

print("\n")
print("=" * 72)
print("END")
print("=" * 72)