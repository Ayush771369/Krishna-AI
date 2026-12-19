import json
import re
import time
import statistics

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


# ============================================================
# CONFIG
# ============================================================

DB_PATH = "./db"
COLLECTION_NAME = "gita"
QUESTIONS_FILE = "eval_questions.json"

DENSE_K = 50
BM25_K = 50
HYBRID_K = 50

RRF_K = 60

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L2-v2"

EVAL_DEPTHS = [3, 5, 10, 20, 50]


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


def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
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

    index = int(
        p * len(values)
    )

    index = min(
        index,
        len(values) - 1
    )

    return values[index]


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    results_by_query,
    eval_depths
):

    num_questions = len(
        results_by_query
    )

    recall_counts = {
        k: 0
        for k in eval_depths
    }

    mrr_scores = {
        k: []
        for k in eval_depths
    }


    for item in results_by_query:

        gold = item["gold"]

        results = item["results"]


        for k in eval_depths:

            top_k = results[:k]

            if gold in top_k:
                recall_counts[k] += 1

            mrr_scores[k].append(
                reciprocal_rank(
                    results,
                    gold,
                    k
                )
            )


    recall = {
        k:
            recall_counts[k] /
            num_questions

        for k in eval_depths
    }


    mrr = {
        k:
            sum(mrr_scores[k]) /
            num_questions

        for k in eval_depths
    }


    return (
        recall,
        mrr,
        recall_counts
    )


# ============================================================
# RRF
# ============================================================

def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    k=60
):

    scores = {}

    # --------------------------------------------------------
    # Dense ranking
    # --------------------------------------------------------

    for rank, verse in enumerate(
        dense_results,
        start=1
    ):

        scores[verse] = (
            scores.get(verse, 0.0)
            +
            1.0 / (k + rank)
        )


    # --------------------------------------------------------
    # BM25 ranking
    # --------------------------------------------------------

    for rank, verse in enumerate(
        bm25_results,
        start=1
    ):

        scores[verse] = (
            scores.get(verse, 0.0)
            +
            1.0 / (k + rank)
        )


    # --------------------------------------------------------
    # Sort by RRF score
    # --------------------------------------------------------

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )


    return [
        verse
        for verse, score
        in ranked
    ]


# ============================================================
# START
# ============================================================

print("=" * 72)
print("KRISHNA AI — HYBRID RETRIEVAL BENCHMARK")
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
    f"Collection size      : "
    f"{collection.count()}"
)


# ============================================================
# LOAD ALL 701 VERSES
# ============================================================

print("\nLoading canonical verses...")

all_data = collection.get(
    include=[
        "documents",
        "metadatas"
    ]
)

documents = all_data["documents"]
metadatas = all_data["metadatas"]


verse_to_document = {}

for document, metadata in zip(
    documents,
    metadatas
):

    verse = metadata_to_verse(
        metadata
    )

    verse_to_document[
        verse
    ] = document


all_verses = list(
    verse_to_document.keys()
)

all_documents = [
    verse_to_document[verse]
    for verse in all_verses
]


print(
    f"Loaded verses        : "
    f"{len(all_verses)}"
)


# ============================================================
# BUILD BM25 INDEX
# ============================================================

print("\nBuilding BM25 index...")

tokenized_documents = [
    tokenize(document)
    for document in all_documents
]

bm25 = BM25Okapi(
    tokenized_documents
)

print("BM25 index ready.")


# ============================================================
# LOAD RERANKER
# ============================================================

print("\nLoading CrossEncoder...")

reranker = CrossEncoder(
    RERANK_MODEL
)

print(
    f"Reranker             : "
    f"{RERANK_MODEL}"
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
    f"Test queries         : "
    f"{len(questions)}"
)


# ============================================================
# RESULT STORAGE
# ============================================================

dense_results = []
bm25_results = []
hybrid_results = []
hybrid_reranked_results = []


dense_latencies = []
bm25_latencies = []
rrf_latencies = []
rerank_latencies = []


# ============================================================
# BENCHMARK
# ============================================================

print("\nRunning benchmark...\n")


for idx, question in enumerate(
    questions,
    start=1
):

    query = get_query_text(
        question
    )

    gold = get_gold_verse(
        question
    )


    # ========================================================
    # 1. DENSE RETRIEVAL
    # ========================================================

    start = time.perf_counter()

    dense_output = collection.query(
        query_texts=[query],
        n_results=DENSE_K,
        include=[
            "metadatas",
            "documents"
        ]
    )

    dense_elapsed = (
        time.perf_counter() - start
    ) * 1000

    dense_latencies.append(
        dense_elapsed
    )


    dense_verses = []

    seen = set()


    for metadata in dense_output[
        "metadatas"
    ][0]:

        verse = metadata_to_verse(
            metadata
        )

        if verse in seen:
            continue

        seen.add(verse)

        dense_verses.append(
            verse
        )


    dense_results.append(
        {
            "id": question.get(
                "id",
                f"q{idx:02d}"
            ),
            "question": query,
            "gold": gold,
            "results": dense_verses
        }
    )


    # ========================================================
    # 2. BM25 RETRIEVAL
    # ========================================================

    start = time.perf_counter()

    tokenized_query = tokenize(
        query
    )

    bm25_scores = bm25.get_scores(
        tokenized_query
    )

    # Get top BM25_K efficiently
    ranked_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:BM25_K]

    bm25_verses = [
        all_verses[i]
        for i in ranked_indices
    ]

    bm25_elapsed = (
        time.perf_counter() - start
    ) * 1000

    bm25_latencies.append(
        bm25_elapsed
    )


    bm25_results.append(
        {
            "id": question.get(
                "id",
                f"q{idx:02d}"
            ),
            "question": query,
            "gold": gold,
            "results": bm25_verses
        }
    )


    # ========================================================
    # 3. RRF HYBRID
    # ========================================================

    start = time.perf_counter()

    fused_verses = reciprocal_rank_fusion(
        dense_verses,
        bm25_verses,
        k=RRF_K
    )

    fused_verses = fused_verses[
        :HYBRID_K
    ]

    rrf_elapsed = (
        time.perf_counter() - start
    ) * 1000

    rrf_latencies.append(
        rrf_elapsed
    )


    hybrid_results.append(
        {
            "id": question.get(
                "id",
                f"q{idx:02d}"
            ),
            "question": query,
            "gold": gold,
            "results": fused_verses
        }
    )


    # ========================================================
    # 4. CROSS-ENCODER RERANK HYBRID RESULTS
    # ========================================================

    candidate_verses = fused_verses[
        :HYBRID_K
    ]


    candidate_documents = [
        verse_to_document[verse]
        for verse in candidate_verses
    ]


    pairs = [
        (
            query,
            document
        )

        for document in candidate_documents
    ]


    start = time.perf_counter()

    rerank_scores = reranker.predict(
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


    ranked = sorted(
        zip(
            candidate_verses,
            rerank_scores
        ),

        key=lambda x: float(x[1]),

        reverse=True
    )


    reranked_verses = [
        verse
        for verse, score
        in ranked
    ]


    hybrid_reranked_results.append(
        {
            "id": question.get(
                "id",
                f"q{idx:02d}"
            ),
            "question": query,
            "gold": gold,
            "results": reranked_verses
        }
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

dense_recall, dense_mrr, dense_counts = calculate_metrics(
    dense_results,
    EVAL_DEPTHS
)

bm25_recall, bm25_mrr, bm25_counts = calculate_metrics(
    bm25_results,
    EVAL_DEPTHS
)

hybrid_recall, hybrid_mrr, hybrid_counts = calculate_metrics(
    hybrid_results,
    EVAL_DEPTHS
)

reranked_recall, reranked_mrr, reranked_counts = calculate_metrics(
    hybrid_reranked_results,
    EVAL_DEPTHS
)


# ============================================================
# LATENCY
# ============================================================

dense_p50 = percentile(
    dense_latencies,
    0.50
)

dense_p95 = percentile(
    dense_latencies,
    0.95
)


bm25_p50 = percentile(
    bm25_latencies,
    0.50
)

bm25_p95 = percentile(
    bm25_latencies,
    0.95
)


rrf_p50 = percentile(
    rrf_latencies,
    0.50
)

rrf_p95 = percentile(
    rrf_latencies,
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


# ============================================================
# PRINT METRICS FUNCTION
# ============================================================

def print_metrics(
    name,
    recall,
    mrr,
    counts
):

    print("\n" + "-" * 72)
    print(name)
    print("-" * 72)

    for k in EVAL_DEPTHS:

        print(
            f"Recall@{k:<2} : "
            f"{recall[k] * 100:6.2f}% "
            f"({counts[k]}/{len(questions)})"
        )

        print(
            f"MRR@{k:<2}    : "
            f"{mrr[k]:.4f}"
        )


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 72)
print("RETRIEVAL RESULTS")
print("=" * 72)


print_metrics(
    "1. DENSE RETRIEVAL",
    dense_recall,
    dense_mrr,
    dense_counts
)


print_metrics(
    "2. BM25 RETRIEVAL",
    bm25_recall,
    bm25_mrr,
    bm25_counts
)


print_metrics(
    "3. DENSE + BM25 → RRF",
    hybrid_recall,
    hybrid_mrr,
    hybrid_counts
)


print_metrics(
    "4. DENSE + BM25 → RRF → L2 RERANKER",
    reranked_recall,
    reranked_mrr,
    reranked_counts
)


# ============================================================
# LATENCY
# ============================================================

print("\n")
print("=" * 72)
print("LATENCY")
print("=" * 72)


print(
    f"\nDense P50             : "
    f"{dense_p50:.2f} ms"
)

print(
    f"Dense P95             : "
    f"{dense_p95:.2f} ms"
)


print(
    f"\nBM25 P50              : "
    f"{bm25_p50:.2f} ms"
)

print(
    f"BM25 P95              : "
    f"{bm25_p95:.2f} ms"
)


print(
    f"\nRRF P50               : "
    f"{rrf_p50:.4f} ms"
)

print(
    f"RRF P95               : "
    f"{rrf_p95:.4f} ms"
)


print(
    f"\nCrossEncoder P50      : "
    f"{rerank_p50:.2f} ms"
)

print(
    f"CrossEncoder P95      : "
    f"{rerank_p95:.2f} ms"
)


# ============================================================
# CANDIDATE RECALL COMPARISON
# ============================================================

print("\n")
print("=" * 72)
print("CANDIDATE RECALL @ 50")
print("=" * 72)


print(
    f"\nDense only            : "
    f"{dense_recall[50] * 100:.2f}%"
)

print(
    f"BM25 only             : "
    f"{bm25_recall[50] * 100:.2f}%"
)

print(
    f"Dense + BM25 (RRF)    : "
    f"{hybrid_recall[50] * 100:.2f}%"
)

print(
    f"Hybrid + reranker     : "
    f"{reranked_recall[50] * 100:.2f}%"
)


# ============================================================
# MISSED QUERIES
# ============================================================

print("\n")
print("=" * 72)
print("QUERIES MISSED BY DENSE BUT RECOVERED BY HYBRID")
print("=" * 72)


for dense_item, hybrid_item in zip(
    dense_results,
    hybrid_results
):

    gold = dense_item["gold"]

    dense_has = (
        gold in dense_item["results"][:50]
    )

    hybrid_has = (
        gold in hybrid_item["results"][:50]
    )


    if not dense_has and hybrid_has:

        print()

        print(
            f"{dense_item['id']}: "
            f"{dense_item['question']}"
        )

        print(
            f"  Gold : "
            f"{list(gold)}"
        )

        print(
            "  Dense top-10 : "
            f"{[list(v) for v in dense_item['results'][:10]]}"
        )

        print(
            "  Hybrid top-10: "
            f"{[list(v) for v in hybrid_item['results'][:10]]}"
        )


# ============================================================
# QUERIES STILL MISSED
# ============================================================

print("\n")
print("=" * 72)
print("QUERIES STILL MISSED BY HYBRID @ 50")
print("=" * 72)


for item in hybrid_results:

    gold = item["gold"]

    if gold not in item["results"][:50]:

        print()

        print(
            f"{item['id']}: "
            f"{item['question']}"
        )

        print(
            f"  Gold : "
            f"{list(gold)}"
        )

        print(
            "  Hybrid: "
            f"{[list(v) for v in item['results'][:20]]}"
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 72)
print("FINAL SUMMARY")
print("=" * 72)


print()

print(
    f"Dense Recall@3          : "
    f"{dense_recall[3] * 100:.2f}%"
)

print(
    f"Hybrid Recall@3         : "
    f"{hybrid_recall[3] * 100:.2f}%"
)

print(
    f"Hybrid+Rerank Recall@3  : "
    f"{reranked_recall[3] * 100:.2f}%"
)


print()

print(
    f"Dense MRR@10            : "
    f"{dense_mrr[10]:.4f}"
)

print(
    f"Hybrid MRR@10           : "
    f"{hybrid_mrr[10]:.4f}"
)

print(
    f"Hybrid+Rerank MRR@10    : "
    f"{reranked_mrr[10]:.4f}"
)


print()

print(
    f"Dense Recall@50         : "
    f"{dense_recall[50] * 100:.2f}%"
)

print(
    f"Hybrid Recall@50        : "
    f"{hybrid_recall[50] * 100:.2f}%"
)

print(
    f"Hybrid+Rerank Recall@50 : "
    f"{reranked_recall[50] * 100:.2f}%"
)


print("\n")
print("=" * 72)
print("END")
print("=" * 72)