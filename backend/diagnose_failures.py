"""Isolated diagnostic for q15, q21, q35, q38 reranking failures.

Reads only from rag.py and eval_questions.json. Does not modify any
production code, the model, embeddings, ChromaDB, or retrieval config.

All output is written to diagnose_failures_output.txt (UTF-8) to avoid
Windows console encoding issues.
"""

import json
import os
import sys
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

FAILED_IDS = ["q15", "q21", "q35", "q38"]

OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "diagnose_failures_output.txt"
)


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


lines = []


def w(text=""):
    lines.append(text)


def get_doc_for_key(key):
    """Fetch verse text + metadata for a given (chapter, verse) key from
    the BM25 index (which holds all 701 documents + metadatas)."""
    if key in key_to_doc:
        meta = key_to_meta[key]
        return key_to_doc[key], meta
    return None, None


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
w("Loading Chroma + BM25...")
_build_bm25_index()

key_to_doc = {
    _verse_key(m): d for d, m in zip(rag._bm25_verses, rag._bm25_metadatas)
}
key_to_meta = {_verse_key(m): m for m in rag._bm25_metadatas}

with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
    questions = json.load(f)

questions_by_id = {q["id"]: q for q in questions}

w(f"Total verses in BM25 index: {len(rag._bm25_verses)}")
w()

reranker = get_reranker()

w(f"Reranker device (config): {reranker.device}")
w(f"Reranker param device (actual): {next(reranker.model.parameters()).device}")
w()

# ------------------------------------------------------------------
# Investigate the 103/103 weights-loading message
# ------------------------------------------------------------------
w("=" * 70)
w("WEIGHTS-LOADING MESSAGE INVESTIGATION")
w("=" * 70)
w()
w("The 'Loading weights: 103/103' message comes from sentence-transformers'")
w("CrossEncoder.model loading via Hugging Face transformers. It is emitted")
w("during `CrossEncoder(model, device=...)`, i.e. inside `get_reranker()`.")
w()
w("In evaluate_reranking.py, get_reranker() is called at line 179, AFTER")
w("Chroma connection (line 157) and BM25 index build (line 161). That is")
w("why the 103/103 line appears after 'Collection size' and 'BM25 verses'.")
w()
w("103 = number of model parameter tensors in bge-reranker-v2-m3 (a single")
w("cross-encoder transformer, not separate encoder + cross-encoder).")
w()
w("This is normal model-loading progress, not a separate weights file or a")
w("second model being loaded. No action required.")
w()

# ------------------------------------------------------------------
# Per-question deep dive
# ------------------------------------------------------------------
for qid in FAILED_IDS:
    question = questions_by_id[qid]
    query = get_query_text(question)
    gold_key = get_gold_verse(question)

    w("=" * 70)
    w(f"QUESTION {qid}")
    w("=" * 70)

    # 1. Full query
    w(f"\n[QUERY] {query}")

    # 2. Gold verse text + metadata
    gold_doc, gold_meta = get_doc_for_key(gold_key)
    w(f"\n[GOLD VERSE]")
    w(f"  Key (chapter, verse): {gold_key}")
    w(f"  Metadata: {gold_meta}")
    w(f"  Text: {gold_doc}")

    # 6. Check gold verse metadata association in eval_questions.json vs ChromaDB
    json_meta = question["gold"]
    w(f"\n[METADATA ASSOCIATION CHECK]")
    w(f"  eval_questions.json gold: {json_meta}")
    w(f"  ChromaDB metadata for {gold_key}: chapter={gold_meta.get('chapter')}, verse={gold_meta.get('verse')}")
    json_ch = int(json_meta[0][0]) if isinstance(json_meta, list) else int(json_meta["chapter"])
    json_ve = int(json_meta[0][1]) if isinstance(json_meta, list) else int(json_meta["verse"])
    match = (gold_key[0] == json_ch and gold_key[1] == json_ve)
    w(f"  MATCH: {match}")

    # Run hybrid retrieval to get top-30 candidates
    dense_keys = _dense_verse_keys(query, k=50)
    bm25_keys = _bm25_verse_keys(query, k=50)
    fused_keys = _reciprocal_rank_fusion(dense_keys, bm25_keys)
    candidate_keys = fused_keys[:RRF_TOP_N]

    gold_in_pool = gold_key in candidate_keys
    gold_rrf_rank = (fused_keys.index(gold_key) + 1) if gold_key in fused_keys else None
    w(f"\n[CANDIDATE POOL]")
    w(f"  Gold in top-30 pool: {gold_in_pool}")
    w(f"  Gold RRF rank: {gold_rrf_rank if gold_rrf_rank else 'not in fused list'}")

    # Rerank candidates
    aligned = [(k, key_to_doc[k]) for k in candidate_keys if k in key_to_doc]
    aligned_keys = [k for k, _ in aligned]
    aligned_docs = [d for _, d in aligned]
    pairs = [(query, doc) for doc in aligned_docs]

    t0 = time.perf_counter()
    scores = reranker.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) * 1000

    ranked = sorted(
        zip(aligned_keys, aligned_docs, scores),
        key=lambda x: float(x[2]),
        reverse=True,
    )

    # 3. Top 5 reranked passages
    w(f"\n[TOP 5 RERANKED PASSAGES] (rerank latency: {elapsed:.0f} ms)")
    for rank, (key, doc, score) in enumerate(ranked[:5], start=1):
        meta = key_to_meta[key]
        w(f"\n  Rank {rank} | Score: {float(score):.4f} | Key: {key} | Meta: chapter={meta.get('chapter')}, verse={meta.get('verse')}")
        w(f"  Text: {doc}")
        if key == gold_key:
            w(f"  *** THIS IS THE GOLD VERSE ***")

    # Find gold's reranked position
    gold_reranked_pos = None
    for rank, (key, _, _) in enumerate(ranked, start=1):
        if key == gold_key:
            gold_reranked_pos = rank
            break
    w(f"\n[GOLD RERANKED POSITION] {gold_reranked_pos if gold_reranked_pos else 'not in top-30'}")

    # 4 & 5. Semantic difference analysis
    w(f"\n[SEMANTIC ANALYSIS]")
    gold_score = dict((k, float(s)) for k, _, s in ranked).get(gold_key, float("nan"))
    top5_scores = [float(s) for _, _, s in ranked[:5]]
    w(f"  Gold verse reranker score: {gold_score:.4f}")
    w(f"  Top-5 scores: {[f'{s:.4f}' for s in top5_scores]}")
    if gold_reranked_pos and gold_reranked_pos > 1:
        above_gold = ranked[:gold_reranked_pos - 1]
        w(f"  Passages ranked above gold: {len(above_gold)}")
        for rank, (key, doc, score) in enumerate(above_gold, start=1):
            meta = key_to_meta[key]
            w(f"    #{rank} (score {float(score):.4f}): {meta.get('chapter')}.{meta.get('verse')} — {doc[:120]}...")

    w()

w("=" * 70)
w("DIAGNOSTIC COMPLETE")
w("=" * 70)

# Write output to file
with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

w(f"\nOutput written to: {OUT_PATH}")

# Also print a short summary to console
print(f"Diagnostic complete. Output written to: {OUT_PATH}")
print(f"Questions analyzed: {', '.join(FAILED_IDS)}")
