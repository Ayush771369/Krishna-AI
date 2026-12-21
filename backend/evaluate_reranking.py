import json
import os
import time

import chromadb
from rank_bm25 import BM25Okapi

import rag
from rag import (
    collection,
    _build_bm25_index,
    _dense_verse_keys,
    _bm25_verse_keys,
    _reciprocal_rank_fusion,
    _verse_key,
    get_reranker,
    USE_RERANKER,
)

# ============================================================
# CONFIG
# ============================================================

DB_PATH = "./db"
COLLECTION_NAME = "gita"
QUESTIONS_FILE = "eval_questions.json"

# First-stage retrieval depth (dense + bm25 each return this many).
FIRST_STAGE_K = 50

# Candidates kept after RRF before cross-encoder reranking.
RRF_TOP_N = 30

# Final ranking depths to report.
EVAL_DEPTHS = [3, 10, 30]

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# ============================================================
# HELPERS
# ============================================================


def normalize_verse(value):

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

    raise KeyError("Question object must contain 'question' or 'query'")


def metadata_to_verse(metadata):

    return int(metadata["chapter"]), int(metadata["verse"])


def reciprocal_rank(results, gold, k):

    for rank, verse in enumerate(results[:k], start=1):
        if verse == gold:
            return 1.0 / rank

    return 0.0


def ndcg(results, gold, k):

    # Binary relevance: the gold verse is the single relevant doc.

    dcg = 0.0

    for rank, verse in enumerate(results[:k], start=1):

        rel = 1.0 if verse == gold else 0.0

        if rel:

            dcg = (2.0 ** rel - 1.0) / __import__("math").log2(rank + 1)

            break

    # Single relevant doc -> ideal DCG is 1.0 (gold at rank 1).

    idcg = 1.0

    return dcg / idcg


def percentile(values, p):

    values = sorted(values)

    if not values:

        return 0.0

    index = int(p * len(values))

    index = min(index, len(values) - 1)

    return values[index]


def dedup_preserve_order(keys):

    seen = set()

    out = []

    for k in keys:

        if k in seen:

            continue

        seen.add(k)

        out.append(k)

    return out


# ============================================================
# LOAD CHROMA + BM25
# ============================================================

print("=" * 72)
print("KRISHNA AI — DENSE / HYBRID / HYBRID+RERANKER COMPARISON")
print("=" * 72)

print("\nConnecting to Chroma...")

print(f"Collection size : {collection.count()}")

print("\nBuilding BM25 index...")

_build_bm25_index()

key_to_doc = {
    _verse_key(m): d
    for d, m in zip(rag._bm25_verses, rag._bm25_metadatas)
}

print(f"BM25 verses     : {len(rag._bm25_verses)}")

# ============================================================
# LOAD RERANKER (timed separately from per-query latency)
# ============================================================

print(f"\nReranker model  : {RERANK_MODEL}")
print(f"USE_RERANKER    : {USE_RERANKER}")

load_start = time.perf_counter()

reranker = get_reranker()

load_elapsed_ms = (time.perf_counter() - load_start) * 1000

if reranker is None:

    print("Reranker        : NOT AVAILABLE (load failed)")

else:

    print("Reranker        : loaded")

# ============================================================
# LOAD QUESTIONS
# ============================================================

with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:

    questions = json.load(f)

print(f"Test queries    : {len(questions)}")

# ============================================================
# RESULT STORAGE
# ============================================================

paths = ["dense", "hybrid", "hybrid_reranked"]

recall_counts = {p: {k: 0 for k in EVAL_DEPTHS} for p in paths}
mrr_scores = {p: {k: [] for k in EVAL_DEPTHS} for p in paths}
ndcg_scores = {p: {k: [] for k in EVAL_DEPTHS} for p in paths}

latencies = {p: [] for p in paths}
rerank_latencies = []

all_results = []

# ============================================================
# BENCHMARK
# ============================================================

print("\nRunning benchmark...\n")

for idx, question in enumerate(questions, start=1):

    query = get_query_text(question)

    gold = get_gold_verse(question)

    # ---------------- Dense ----------------
    start = time.perf_counter()

    dense_keys = dedup_preserve_order(_dense_verse_keys(query, k=FIRST_STAGE_K))

    dense_elapsed = (time.perf_counter() - start) * 1000

    # ---------------- Hybrid (RRF) ----------------
    start = time.perf_counter()

    bm25_keys = _bm25_verse_keys(query, k=FIRST_STAGE_K)

    fused_keys = _reciprocal_rank_fusion(dense_keys, bm25_keys)

    hybrid_keys = dedup_preserve_order(fused_keys)

    hybrid_elapsed = (time.perf_counter() - start) * 1000

    # ---------------- Hybrid + Reranker ----------------
    start = time.perf_counter()

    candidate_keys = hybrid_keys[:RRF_TOP_N]

    candidate_docs = [
        key_to_doc[k] for k in candidate_keys if k in key_to_doc
    ]

    if reranker is not None and candidate_docs:

        pairs = [(query, doc) for doc in candidate_docs]

        scores = reranker.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False
        )

        ranked = sorted(
            zip(candidate_keys, candidate_docs, scores),
            key=lambda x: float(x[2]),
            reverse=True
        )

        reranked_keys = [k for k, _, _ in ranked]

    else:

        reranked_keys = list(candidate_keys)

    rerank_elapsed = (time.perf_counter() - start) * 1000

    # ---------------- Store ----------------
    path_results = {
        "dense": dense_keys,
        "hybrid": hybrid_keys,
        "hybrid_reranked": reranked_keys,
    }

    path_latencies = {
        "dense": dense_elapsed,
        "hybrid": hybrid_elapsed,
        "hybrid_reranked": hybrid_elapsed + rerank_elapsed,
    }

    for p in paths:

        latencies[p].append(path_latencies[p])

        ranked = path_results[p]

        for k in EVAL_DEPTHS:

            top_k = ranked[:k]

            if gold in top_k:

                recall_counts[p][k] += 1

            mrr_scores[p][k].append(reciprocal_rank(ranked, gold, k))
            ndcg_scores[p][k].append(ndcg(ranked, gold, k))

    rerank_latencies.append(rerank_elapsed)

    all_results.append(
        {
            "id": question.get("id", f"q{idx:02d}"),
            "question": query,
            "gold": gold,
            "dense": dense_keys,
            "hybrid": hybrid_keys,
            "hybrid_reranked": reranked_keys,
            "dense_latency_ms": dense_elapsed,
            "hybrid_latency_ms": hybrid_elapsed,
            "rerank_latency_ms": rerank_elapsed,
        }
    )

# ============================================================
# AGGREGATE METRICS
# ============================================================

num_questions = len(questions)


def aggregate(path):

    recall = {
        k: recall_counts[path][k] / num_questions
        for k in EVAL_DEPTHS
    }

    mrr = {
        k: sum(mrr_scores[path][k]) / num_questions
        for k in EVAL_DEPTHS
    }

    ndcg_avg = {
        k: sum(ndcg_scores[path][k]) / num_questions
        for k in EVAL_DEPTHS
    }

    return recall, mrr, ndcg_avg


dense_recall, dense_mrr, dense_ndcg = aggregate("dense")
hybrid_recall, hybrid_mrr, hybrid_ndcg = aggregate("hybrid")
rerank_recall, rerank_mrr, rerank_ndcg = aggregate("hybrid_reranked")

# ============================================================
# RESULTS TABLE
# ============================================================

def fmt_pct(x):
    return f"{x * 100:6.2f}%"


print("=" * 72)
print("RETRIVAL COMPARISON (41 questions)")
print("=" * 72)

print(f"\n{'Path':<20} " + " ".join(f"Recall@{k:<5}" for k in EVAL_DEPTHS)
      + f" {'MRR@10':<8} {'nDCG@10':<8}")

for name, rec, mrr_v, ndcg_v in [
    ("DENSE", dense_recall, dense_mrr, dense_ndcg),
    ("HYBRID (RRF)", hybrid_recall, hybrid_mrr, hybrid_ndcg),
    ("HYBRID+RERANKER", rerank_recall, rerank_mrr, rerank_ndcg),
]:

    rec_str = " ".join(fmt_pct(rec[k]) for k in EVAL_DEPTHS)

    print(
        f"{name:<20} {rec_str}  "
        f"{mrr_v[10]:.4f}      {ndcg_v[10]:.4f}"
    )

# Candidate Recall@30 (pre-rerank) vs final Recall@3 (post-rerank).
print()
print("-" * 72)
print(
    f"Candidate Recall@30 (pre-rerank, hybrid pool) : "
    f"{fmt_pct(hybrid_recall[30])}"
)
print(
    f"Final Recall@3 (post-rerank)                  : "
    f"{fmt_pct(rerank_recall[3])}"
)

# ============================================================
# LATENCY
# ============================================================

print()
print("=" * 72)
print("LATENCY")
print("=" * 72)

print(f"\nModel load time (one-time) : {load_elapsed_ms:.2f} ms")

print(f"\n{'Path':<20} {'avg ms':<9} {'P50 ms':<9} {'P95 ms':<9}")

for name, p in [
    ("DENSE", "dense"),
    ("HYBRID (RRF)", "hybrid"),
    ("HYBRID+RERANKER", "hybrid_reranked"),
]:

    vals = latencies[p]

    print(
        f"{name:<20} {sum(vals)/len(vals):<9.2f} "
        f"{percentile(vals, 0.50):<9.2f} {percentile(vals, 0.95):<9.2f}"
    )

if rerank_latencies:

    print(
        f"\nRerank only avg        : {sum(rerank_latencies)/len(rerank_latencies):.2f} ms"
    )
    print(
        f"Rerank only P50        : {percentile(rerank_latencies, 0.50):.2f} ms"
    )
    print(
        f"Rerank only P95        : {percentile(rerank_latencies, 0.95):.2f} ms"
    )

# ============================================================
# MISSED QUERIES
# ============================================================

print()
print("=" * 72)
print("QUERIES MISSED BY HYBRID+RERANKER @ 3")
print("=" * 72)

missed = [r for r in all_results if r["gold"] not in r["hybrid_reranked"][:3]]

if not missed:

    print("\nNo misses @ 3.")

else:

    for r in missed:

        print()
        print(f"{r['id']}: {r['question']}")
        print(f"  Gold      : {list(r['gold'])}")
        print(f"  Hybrid    : {[list(v) for v in r['hybrid'][:10]]}")
        print(f"  Reranked  : {[list(v) for v in r['hybrid_reranked'][:10]]}")

print()
print("=" * 72)
print("END")
print("=" * 72)
