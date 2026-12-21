import os # type: ignore
import chromadb # type: ignore
import re
from rank_bm25 import BM25Okapi # type: ignore
from sentence_transformers import CrossEncoder # type: ignore

client = chromadb.PersistentClient(path="./db")

collection = client.get_collection(name="gita")

def retrieve_verses(query, n_results=3):

    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )

    verses = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = "\n".join(verses)

    return context, metadatas


# ---------------------------------------------------------------------------
# BM25 (keyword / lexical) retrieval
# ---------------------------------------------------------------------------

_bm25_index = None
_bm25_verses = None
_bm25_metadatas = None


def _verse_key(meta: dict) -> tuple:

    return int(meta["chapter"]), int(meta["verse"])


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _build_bm25_index() -> None:

    global _bm25_index, _bm25_verses, _bm25_metadatas

    if _bm25_index is not None:
        return

    all_data = collection.get(include=["documents", "metadatas"])
    documents = all_data["documents"]
    metadatas = all_data["metadatas"]

    tokenized_docs = [_tokenize(doc) for doc in documents]

    _bm25_index = BM25Okapi(tokenized_docs)
    _bm25_verses = documents
    _bm25_metadatas = metadatas


def retrieve_verses_bm25(query, n_results=3):

    _build_bm25_index()

    tokenized_query = _tokenize(query)
    scores = _bm25_index.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:n_results]

    verses = [_bm25_verses[i] for i in ranked_indices]
    metadatas = [_bm25_metadatas[i] for i in ranked_indices]

    context = "\n".join(verses)

    return context, metadatas


# ---------------------------------------------------------------------------
# Hybrid retrieval — dense (Chroma semantic) + BM25 (keyword), fused with
# Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------

_RRF_K = 60
_HYBRID_CANDIDATE_K = 50


# ---------------------------------------------------------------------------
# Cross-encoder reranking (BAAI/bge-reranker-v2-m3)
#
# Loaded lazily as a singleton. Off by default; enable with
# KRISHNA_USE_RERANKER=true. Attempts CUDA, falls back to CPU on OOM.
# ---------------------------------------------------------------------------

_RERANKER = None
_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
USE_RERANKER = os.environ.get("KRISHNA_USE_RERANKER", "").lower() == "true"


def _cuda_available():

    try:

        import torch  # type: ignore

        return bool(torch.cuda.is_available())

    except Exception:

        return False


def get_reranker():

    global _RERANKER

    if _RERANKER is not None:

        return _RERANKER

    device = "cuda" if _cuda_available() else "cpu"

    try:

        _RERANKER = CrossEncoder(
            _RERANKER_MODEL,
            device=device
        )

    except Exception:

        # CUDA out of memory or any CUDA problem: fall back to CPU.

        if device == "cuda":

            try:

                _RERANKER = CrossEncoder(
                    _RERANKER_MODEL,
                    device="cpu"
                )

            except Exception:

                _RERANKER = None

        else:

            _RERANKER = None

    return _RERANKER


def _dense_verse_keys(query, k=_HYBRID_CANDIDATE_K):

    results = collection.query(
        query_texts=[query],
        n_results=k
    )
    metadatas = results["metadatas"][0]
    return [_verse_key(m) for m in metadatas]


def _bm25_verse_keys(query, k=_HYBRID_CANDIDATE_K):

    _build_bm25_index()

    tokenized_query = _tokenize(query)
    scores = _bm25_index.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    return [_bm25_verses_idx_to_key(i) for i in ranked_indices]


def _bm25_verses_idx_to_key(idx):

    return _verse_key(_bm25_metadatas[idx])


def _reciprocal_rank_fusion(dense_keys, bm25_keys, k=_RRF_K):

    scores = {}

    for rank, verse in enumerate(dense_keys, start=1):
        scores[verse] = scores.get(verse, 0.0) + 1.0 / (k + rank)

    for rank, verse in enumerate(bm25_keys, start=1):
        scores[verse] = scores.get(verse, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [verse for verse, _ in ranked]


def _metadatas_for_keys(keys):

    key_to_meta = {_verse_key(m): m for m in _bm25_metadatas}
    return [key_to_meta[k] for k in keys if k in key_to_meta]


def retrieve_verses_hybrid(query, n_results=3):

    dense_keys = _dense_verse_keys(query)
    bm25_keys = _bm25_verse_keys(query)

    fused_keys = _reciprocal_rank_fusion(dense_keys, bm25_keys)
    top_keys = fused_keys[:n_results]

    metadatas = _metadatas_for_keys(top_keys)

    # Build context from documents matching the fused order
    key_to_doc = {
        _verse_key(m): d
        for d, m in zip(_bm25_verses, _bm25_metadatas)
    }
    verses = [key_to_doc[k] for k in top_keys if k in key_to_doc]

    context = "\n".join(verses)

    return context, metadatas


def retrieve_verses_hybrid_reranked(query, n_results=3, rrf_top_n=30):

    # Stage 1: existing hybrid fusion (logic unchanged).

    dense_keys = _dense_verse_keys(query)

    _build_bm25_index()  # ensure BM25 index is built for document lookup

    bm25_keys = _bm25_verse_keys(query)

    fused_keys = _reciprocal_rank_fusion(dense_keys, bm25_keys)

    # Keep the top rrf_top_n candidates (e.g. RRF top 30).

    candidate_keys = fused_keys[:rrf_top_n]

    # Verse-level documents for the candidates.

    key_to_doc = {
        _verse_key(m): d
        for d, m in zip(_bm25_verses, _bm25_metadatas)
    }

    candidate_docs = [
        key_to_doc[k] for k in candidate_keys if k in key_to_doc
    ]

    # De-duplicate at verse level (fused keys are already unique, but be safe).

    seen = set()

    uniq_keys = []

    uniq_docs = []

    for k, d in zip(candidate_keys, candidate_docs):

        if k in seen:

            continue

        seen.add(k)

        uniq_keys.append(k)

        uniq_docs.append(d)

    # Stage 2: cross-encoder reranking.

    reranker = get_reranker()

    if reranker is not None and uniq_docs:

        pairs = [(query, doc) for doc in uniq_docs]

        scores = reranker.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False
        )

        ranked = sorted(
            zip(uniq_keys, uniq_docs, scores),
            key=lambda x: float(x[2]),
            reverse=True
        )

        final_keys = [k for k, _, _ in ranked]

    else:

        # Reranker unavailable: keep the RRF order (graceful degradation).

        final_keys = list(uniq_keys)

    top_keys = final_keys[:n_results]

    metadatas = _metadatas_for_keys(top_keys)

    verses = [key_to_doc[k] for k in top_keys if k in key_to_doc]

    context = "\n".join(verses)

    return context, metadatas