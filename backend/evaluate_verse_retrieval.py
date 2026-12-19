import json
import time
import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIG
# ============================================================

DB_PATH = "./db"
COLLECTION_NAME = "gita"
QUESTIONS_FILE = "eval_questions.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# IMPORTANT:
# We retrieve 50 candidates so we can measure whether the
# correct verse exists deeper in the candidate pool.
RAW_RETRIEVAL_DEPTH = 50

EVAL_DEPTHS = [3, 5, 10, 20, 50]


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 68)
print("KRISHNA AI — VERSE-LEVEL RETRIEVAL BENCHMARK")
print("=" * 68)

print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)


# ============================================================
# LOAD CHROMA
# ============================================================

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print(f"Collection size      : {collection.count()}")
print(f"Test questions file  : {QUESTIONS_FILE}")
print(f"Raw retrieval depth  : {RAW_RETRIEVAL_DEPTH}")
print(f"Evaluation depths    : {tuple(EVAL_DEPTHS)}")


# ============================================================
# LOAD QUESTIONS
# ============================================================

with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
    questions = json.load(f)


# ============================================================
# HELPERS
# ============================================================

def normalize_verse(value):
    """
    Convert different possible representations into:
        (chapter, verse)

    Examples:
        [2, 47]       -> (2, 47)
        [2, "47"]     -> (2, 47)
        {"chapter":2, "verse":47} -> (2, 47)
    """

    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])

    if isinstance(value, dict):
        return int(value["chapter"]), int(value["verse"])

    raise ValueError(f"Unsupported verse format: {value}")


def get_gold_verse(question):
    """
    Extract gold verse from the benchmark question.
    """

    # Expected format:
    # {
    #   "question": "...",
    #   "gold": [[2, 47]]
    # }

    gold = question["gold"]

    if isinstance(gold, list) and len(gold) > 0:
        return normalize_verse(gold[0])

    return normalize_verse(gold)


def get_query_text(question):
    """
    Supports either:
        {"question": "..."}
    or
        {"query": "..."}
    """

    if "question" in question:
        return question["question"]

    if "query" in question:
        return question["query"]

    raise KeyError(
        "Question object must contain either 'question' or 'query'"
    )


def metadata_to_verse(metadata):
    """
    Convert Chroma metadata into:
        (chapter, verse)
    """

    chapter = int(metadata["chapter"])
    verse = int(metadata["verse"])

    return chapter, verse


def reciprocal_rank(results, gold, k):
    """
    Reciprocal rank of the gold verse within top-k.
    """

    for rank, verse in enumerate(results[:k], start=1):
        if verse == gold:
            return 1.0 / rank

    return 0.0


# ============================================================
# BENCHMARK
# ============================================================

results_by_question = []

latencies = []

recall_counts = {
    k: 0
    for k in EVAL_DEPTHS
}

mrr_scores = {
    k: []
    for k in EVAL_DEPTHS
}


print("\nRunning benchmark...\n")

for idx, question in enumerate(questions, start=1):

    query = get_query_text(question)
    gold = get_gold_verse(question)

    start = time.perf_counter()

    results = collection.query(
        query_texts=[query],
        n_results=RAW_RETRIEVAL_DEPTH
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    latencies.append(elapsed_ms)

    metadatas = results["metadatas"][0]

    # --------------------------------------------------------
    # Convert retrieved documents -> unique verses
    # --------------------------------------------------------

    retrieved_verses = []

    seen = set()

    for metadata in metadatas:

        verse = metadata_to_verse(metadata)

        if verse not in seen:
            retrieved_verses.append(verse)
            seen.add(verse)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    for k in EVAL_DEPTHS:

        top_k = retrieved_verses[:k]

        if gold in top_k:
            recall_counts[k] += 1

        mrr = reciprocal_rank(
            retrieved_verses,
            gold,
            k
        )

        mrr_scores[k].append(mrr)

    results_by_question.append(
        {
            "id": question.get(
                "id",
                f"q{idx:02d}"
            ),
            "question": query,
            "gold": gold,
            "retrieved": retrieved_verses,
            "latency_ms": elapsed_ms
        }
    )


# ============================================================
# AGGREGATE METRICS
# ============================================================

num_questions = len(questions)

recall = {
    k: recall_counts[k] / num_questions
    for k in EVAL_DEPTHS
}

mrr = {
    k: sum(mrr_scores[k]) / num_questions
    for k in EVAL_DEPTHS
}


# ============================================================
# LATENCY
# ============================================================

latencies_sorted = sorted(latencies)

avg_latency = sum(latencies) / len(latencies)

p50_index = int(0.50 * len(latencies_sorted))

p95_index = int(0.95 * len(latencies_sorted))

p50_latency = latencies_sorted[
    min(p50_index, len(latencies_sorted) - 1)
]

p95_latency = latencies_sorted[
    min(p95_index, len(latencies_sorted) - 1)
]


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 68)
print("RESULTS")
print("-" * 68)

for k in EVAL_DEPTHS:

    hits = recall_counts[k]

    print(
        f"Verse Recall@{k:<2}     : "
        f"{recall[k] * 100:6.2f}% "
        f"({hits}/{num_questions})"
    )

    print(
        f"MRR@{k:<2}              : "
        f"{mrr[k]:.4f}"
    )


print()

print(
    f"Average latency       : "
    f"{avg_latency:.2f} ms"
)

print(
    f"P50 latency            : "
    f"{p50_latency:.2f} ms"
)

print(
    f"P95 latency            : "
    f"{p95_latency:.2f} ms"
)


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

total_raw_slots = 0
duplicate_slots = 0

for result in results_by_question:

    raw_count = RAW_RETRIEVAL_DEPTH

    unique_count = len(
        result["retrieved"]
    )

    total_raw_slots += raw_count

    duplicate_slots += (
        raw_count - unique_count
    )


duplicate_rate = (
    duplicate_slots / total_raw_slots
    if total_raw_slots > 0
    else 0
)


print()

print(
    f"Raw top-{RAW_RETRIEVAL_DEPTH} slots    : "
    f"{total_raw_slots}"
)

print(
    f"Duplicate verse slots: "
    f"{duplicate_slots}"
)

print(
    f"Duplicate slot rate  : "
    f"{duplicate_rate * 100:.2f}%"
)


# ============================================================
# MISSED QUERIES AT @50
# ============================================================

print("\n" + "=" * 68)
print(f"MISSED QUERIES @ {RAW_RETRIEVAL_DEPTH}")
print("=" * 68)

missed = []

for result in results_by_question:

    gold = result["gold"]
    retrieved = result["retrieved"]

    if gold not in retrieved[:RAW_RETRIEVAL_DEPTH]:

        missed.append(result)


if not missed:

    print(
        f"\nExcellent: every gold verse was found "
        f"within the top-{RAW_RETRIEVAL_DEPTH} candidates."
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
            f"{[list(v) for v in result['retrieved']]}"
        )


# ============================================================
# CANDIDATE RECALL INTERPRETATION
# ============================================================

print("\n" + "=" * 68)
print("CANDIDATE-POOL DIAGNOSIS")
print("=" * 68)

recall_10 = recall[10]
recall_20 = recall[20]
recall_50 = recall[50]

print()

print(
    f"Gold verse found by top-10 : "
    f"{recall_10 * 100:.2f}%"
)

print(
    f"Gold verse found by top-20 : "
    f"{recall_20 * 100:.2f}%"
)

print(
    f"Gold verse found by top-50 : "
    f"{recall_50 * 100:.2f}%"
)

print()

if recall_50 >= 0.90:

    print(
        "DIAGNOSIS: Strong candidate recall."
    )

    print(
        "A reranker is likely the next useful experiment."
    )

elif recall_50 >= 0.75:

    print(
        "DIAGNOSIS: Moderate candidate recall."
    )

    print(
        "Reranking may help, but improving the first-stage "
        "retriever should also be considered."
    )

else:

    print(
        "DIAGNOSIS: Weak candidate recall."
    )

    print(
        "Do NOT add a reranker yet."
    )

    print(
        "First improve the retriever using a better embedding "
        "model, hybrid retrieval, or query reformulation."
    )


print("\n" + "=" * 68)
print("END")
print("=" * 68)