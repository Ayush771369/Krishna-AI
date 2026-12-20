import chromadb # type: ignore
import re
from rank_bm25 import BM25Okapi # type: ignore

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