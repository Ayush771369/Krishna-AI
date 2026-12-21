"""Isolated diagnostic for the bge-reranker-v2-m3 reranking path.

Reads only from rag.py and eval_questions.json. Does not modify any
production code, the model, embeddings, ChromaDB, or retrieval config.

Reports:
  - Actual model parameter device (CUDA vs CPU)
  - Tokenizer max sequence length and real tokenized input lengths
  - Per-question: RRF rank of gold, reranked position, gold score vs top-3 scores
  - Three-way miss accounting: outside top-30 pool / in pool below top-3 / in top-3
  - CUDA-synchronized inference timing
"""

import json
import os
import time

import torch

import rag
from rag import (
    collection,
    _build_bm25_index,
    _dense_verse_keys,
    _bm25_verse_keys,
    _reciprocal_rank_fusion,
    _verse_key,
    get_reranker,
)

QUESTIONS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "eval_questions.json"
)

RRF_TOP_N = 30
BATCH_SIZE = 16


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

    return question.get("question") or question.get("query")


print("=" * 60)
print("RERANKER DIAGNOSTIC (isolated — no production changes)")
print("=" * 60)

# ------------------------------------------------------------------
# 6. GPU verification — actual parameter device, not just availability
# ------------------------------------------------------------------
print("\n[GPU] torch.cuda.is_available():", torch.cuda.is_available())
cuda_available = bool(torch.cuda.is_available())

if cuda_available:
    print("[GPU] device_count:", torch.cuda.device_count())
    print("[GPU] current_device:", torch.cuda.current_device())
    print("[GPU] name:", torch.cuda.get_device_name(0))
    print(
        "[GPU] total_mem_GB:",
        f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}",
    )

reranker = get_reranker()

# Configured device string:
print("[GPU] reranker.device (config):", reranker.device)

# Actual placement of model parameters (the ground truth):
param_device = next(reranker.model.parameters()).device
print("[GPU] model param device (actual):", param_device)

if cuda_available:
    print("[GPU] mem_allocated_MB:", f"{torch.cuda.memory_allocated() / 1e6:.1f}")
    print("[GPU] mem_reserved_MB:", f"{torch.cuda.memory_reserved() / 1e6:.1f}")

# ------------------------------------------------------------------
# 7. Sequence length — model max and real tokenized lengths
# ------------------------------------------------------------------
print("\n[SEQ] tokenizer.model_max_length:", reranker.tokenizer.model_max_length)

# Tokenize one full candidate pool (30 pairs) to see real lengths.
# (questions loaded below; full-pool measurement happens there.)
sample_pair = (
    "What is dharma?",
    "You have a right to perform your prescribed duty.",
)
sample_tok = reranker.tokenizer(
    sample_pair[0], sample_pair[1], truncation=True, padding=False, return_tensors="pt"
)
print(
    "[SEQ] sample pair tokenized length (no padding):",
    sample_tok["input_ids"].shape[1],
)

# ------------------------------------------------------------------
# Load Chroma + BM25 + questions
# ------------------------------------------------------------------
print("\nLoading Chroma + BM25...")
_build_bm25_index()

key_to_doc = {
    _verse_key(m): d for d, m in zip(rag._bm25_verses, rag._bm25_metadatas)
}

with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
    questions = json.load(f)

print(f"Questions: {len(questions)}")
print(f"RRF top N: {RRF_TOP_N}")

# Full-pool tokenized length distribution for question q01:
first_q = get_query_text(questions[0])
dense_keys = _dense_verse_keys(first_q, k=50)
bm25_keys = _bm25_verse_keys(first_q, k=50)
fused_keys = _reciprocal_rank_fusion(dense_keys, bm25_keys)
candidate_keys = fused_keys[:RRF_TOP_N]
aligned_pairs = [
    (first_q, key_to_doc[k]) for k in candidate_keys if k in key_to_doc
]
if aligned_pairs:
    # Batched tokenization with dynamic padding (matches what
    # CrossEncoder.predict does internally).
    batch_tok = reranker.tokenizer(
        [p[0] for p in aligned_pairs],
        [p[1] for p in aligned_pairs],
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    # Actual unpadded lengths per pair, derived from the attention mask
    # (not the padded tensor width, which would overstate the average).
    per_row_lengths = [
        int(sum(mask)) for mask in batch_tok["attention_mask"].tolist()
    ]
    print(
        "[SEQ] q01 pool: min=%d max=%d avg=%.1f tokens over %d pairs"
        % (
            min(per_row_lengths),
            max(per_row_lengths),
            sum(per_row_lengths) / len(per_row_lengths),
            len(per_row_lengths),
        )
    )

# ------------------------------------------------------------------
# Benchmark loop with three-way accounting
# ------------------------------------------------------------------
outside_pool = 0
in_pool_below_top3 = 0
in_pool_top3 = 0

print("\n" + "=" * 60)
print("PER-QUESTION DIAGNOSTICS (misses only)")
print("=" * 60)

for idx, question in enumerate(questions, start=1):
    query = get_query_text(question)
    gold = get_gold_verse(question)

    dense_keys = _dense_verse_keys(query, k=50)
    bm25_keys = _bm25_verse_keys(query, k=50)
    fused_keys = _reciprocal_rank_fusion(dense_keys, bm25_keys)

    # 4. RRF rank of gold (1-based) within the full fused list.
    gold_rrf_rank = (fused_keys.index(gold) + 1) if gold in fused_keys else None

    candidate_keys = fused_keys[:RRF_TOP_N]
    gold_in_pool = gold in candidate_keys

    # 3. Category 1: gold outside the top-30 pool.
    if not gold_in_pool:
        outside_pool += 1
        print(f"\n{question['id']}: {query}")
        print(f"  Gold           : {list(gold)}")
        print(f"  In top-30 pool : NO")
        print(f"  RRF rank       : {gold_rrf_rank if gold_rrf_rank else 'not in fused list'}")
        print(f"  => NOT RERANKED (gold outside candidate pool)")
        continue

    # 1. Candidate alignment — filter keys and docs TOGETHER so they
    #    always stay aligned even when a key is missing from key_to_doc.
    aligned = [(k, key_to_doc[k]) for k in candidate_keys if k in key_to_doc]
    aligned_keys = [k for k, _ in aligned]
    aligned_docs = [d for _, d in aligned]

    pairs = [(query, doc) for doc in aligned_docs]

    # 8. CUDA-synchronized inference timing.
    t0 = time.perf_counter()
    scores = reranker.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
    )
    if cuda_available:
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) * 1000

    # Zip aligned lists (all same length now) with scores.
    ranked = sorted(
        zip(aligned_keys, aligned_docs, scores),
        key=lambda x: float(x[2]),
        reverse=True,
    )
    reranked_keys = [k for k, _, _ in ranked]

    if gold in reranked_keys[:3]:
        # 3. Category 3: gold successfully in top-3.
        in_pool_top3 += 1
        continue

    # 3. Category 2: gold in pool but ranked below top-3 — a miss.
    in_pool_below_top3 += 1
    gold_pos = reranked_keys.index(gold) + 1

    # 5. Reranker scores — gold vs top-3.
    score_map = {k: float(s) for k, _, s in ranked}
    gold_score = score_map.get(gold, float("nan"))
    top3_scores = [float(s) for _, _, s in ranked[:3]]

    print(f"\n{question['id']}: {query}")
    print(f"  Gold           : {list(gold)}")
    print(f"  In top-30 pool : YES")
    print(f"  RRF rank       : {gold_rrf_rank}")
    print(f"  Reranked pos   : {gold_pos}")
    print(f"  Gold score     : {gold_score:.4f}")
    print(f"  Top-3 scores   : {[f'{s:.4f}' for s in top3_scores]}")
    print(f"  Top-3 reranked : {[list(k) for k in reranked_keys[:3]]}")
    print(f"  Rerank latency : {elapsed:.0f} ms")

# ------------------------------------------------------------------
# 3. Summary — three-way accounting
# ------------------------------------------------------------------
total = len(questions)
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Total questions : {total}")
print(f"  Gold in top-3 after rerank        : {in_pool_top3}")
print(f"  Gold in pool but ranked below top3: {in_pool_below_top3}")
print(f"  Gold outside top-30 pool          : {outside_pool}")
print(f"  Total misses @3                   : {outside_pool + in_pool_below_top3}")
print("=" * 60)
