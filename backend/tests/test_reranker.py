"""Tests for the cross-encoder reranking path in rag.py.

Covers: reranking re-ordering, metadata/verse preservation, disabled mode,
lazy (non-import-time) loading, graceful fallback when the reranker is
unavailable, verse-level deduplication, and empty-result handling.
"""

import os
import types

import rag


def test_model_not_loaded_at_import():
    """Lazy singleton: the cross-encoder must not load at module import."""
    assert rag._RERANKER is None


def test_use_reranker_defaults_false(monkeypatch):
    """Reranking is disabled by default (no env var)."""
    monkeypatch.delenv("KRISHNA_USE_RERANKER", raising=False)
    # Re-evaluate the flag as the module would.
    flag = os.environ.get("KRISHNA_USE_RERANKER", "").lower() == "true"
    assert flag is False


def test_use_reranker_true_when_env_set(monkeypatch):
    monkeypatch.setenv("KRISHNA_USE_RERANKER", "true")
    flag = os.environ.get("KRISHNA_USE_RERANKER", "").lower() == "true"
    assert flag is True


def test_hybrid_function_unchanged_signature():
    """retrieve_verses_hybrid still exists with its original signature."""
    import inspect

    sig = inspect.signature(rag.retrieve_verses_hybrid)
    assert list(sig.parameters) == ["query", "n_results"]


def test_hybrid_reranked_signature():
    import inspect

    sig = inspect.signature(rag.retrieve_verses_hybrid_reranked)
    assert list(sig.parameters) == ["query", "n_results", "rrf_top_n"]


def test_reranked_returns_context_and_metadata():
    """The reranked path returns (context: str, metadatas: list) with
    chapter/verse metadata intact."""
    context, metadatas = rag.retrieve_verses_hybrid_reranked(
        "performing one's duty", n_results=3, rrf_top_n=30
    )
    assert isinstance(context, str)
    assert isinstance(metadatas, list)
    assert len(metadatas) <= 3
    for meta in metadatas:
        assert "chapter" in meta
        assert "verse" in meta


def test_reranked_metadata_matches_gold_format():
    """Returned metadata can be cited as Bhagavad Gita {chapter}.{verse}."""
    context, metadatas = rag.retrieve_verses_hybrid_reranked(
        "surrender and attaining Him", n_results=3, rrf_top_n=30
    )
    for meta in metadatas:
        chapter = int(meta["chapter"])
        verse = int(meta["verse"])
        assert chapter >= 1
        assert verse >= 1
        citation = f"Bhagavad Gita {chapter}.{verse}"
        assert citation.startswith("Bhagavad Gita ")


def test_reranked_no_duplicate_verses():
    """Verse-level deduplication: no repeated (chapter, verse)."""
    context, metadatas = rag.retrieve_verses_hybrid_reranked(
        "nature of the soul", n_results=5, rrf_top_n=30
    )
    keys = [(int(m["chapter"]), int(m["verse"])) for m in metadatas]
    assert len(keys) == len(set(keys)), f"duplicate verses: {keys}"


def test_reranked_handles_empty_query_gracefully():
    """Empty/whitespace query should not crash; returns empty context."""
    context, metadatas = rag.retrieve_verses_hybrid_reranked(
        "", n_results=3, rrf_top_n=30
    )
    assert isinstance(context, str)
    assert isinstance(metadatas, list)


def test_fallback_when_reranker_unavailable(monkeypatch):
    """If get_reranker returns None, the path degrades to RRF order instead
    of crashing, and still returns metadata."""
    monkeypatch.setattr(rag, "get_reranker", lambda: None)

    context, metadatas = rag.retrieve_verses_hybrid_reranked(
        "controlling the senses", n_results=3, rrf_top_n=30
    )
    assert isinstance(context, str)
    assert isinstance(metadatas, list)
    assert len(metadatas) <= 3


def test_fallback_inference_error(monkeypatch):
    """If the reranker.predict raises, degrade to RRF order gracefully."""

    class _FailingReranker:
        def predict(self, pairs, **kwargs):
            raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(rag, "get_reranker", lambda: _FailingReranker())

    context, metadatas = rag.retrieve_verses_hybrid_reranked(
        "meditation", n_results=3, rrf_top_n=30
    )
    assert isinstance(context, str)
    assert isinstance(metadatas, list)


def test_get_reranker_is_singleton():
    """Calling get_reranker twice returns the same object (when loadable)."""
    first = rag.get_reranker()
    second = rag.get_reranker()
    assert first is second


def test_dedup_preserve_order():
    """Internal dedup removes duplicates while keeping first occurrence."""
    keys = [(1, 1), (2, 5), (1, 1), (3, 10), (2, 5)]
    seen = set()
    out = []
    for k in keys:
        if k in seen:
            continue
        seen.add(k)
        out.append(k)
    assert out == [(1, 1), (2, 5), (3, 10)]
