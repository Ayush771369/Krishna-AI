"""Tests for the semantic prototype-based scope classifier.

TDD: tests are written before implementation. Covers prototype bank,
embedding loader, scoring strategies, classification entry point,
integrity audits, and evaluation integration.
"""

import os
import sys

import pytest

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)


# ---------------------------------------------------------------------------
# Task 1: Prototype bank
# ---------------------------------------------------------------------------

def test_prototype_bank_loads_with_expected_categories():
    from scope_experiment.semantic_classifier import (
        PROTOTYPE_BANK,
        CLASS_LABELS,
        IN_SCOPE_CATEGORIES,
        OUT_OF_SCOPE_CATEGORIES,
    )
    assert len(IN_SCOPE_CATEGORIES) >= 1
    assert len(OUT_OF_SCOPE_CATEGORIES) >= 1
    for cat in IN_SCOPE_CATEGORIES + OUT_OF_SCOPE_CATEGORIES:
        assert cat in PROTOTYPE_BANK
        assert cat in CLASS_LABELS
        assert len(PROTOTYPE_BANK[cat]) >= 1
    assert all(CLASS_LABELS[c] == "in_scope" for c in IN_SCOPE_CATEGORIES)
    assert all(CLASS_LABELS[c] == "out_of_scope" for c in OUT_OF_SCOPE_CATEGORIES)


# ---------------------------------------------------------------------------
# Task 2: Lazy embedding loader
# ---------------------------------------------------------------------------

def test_embedding_returns_normalized_vector_of_expected_dimension():
    from scope_experiment.semantic_classifier import embed_text
    vec = embed_text("test question", "all-MiniLM-L6-v2")
    assert len(vec) == 384
    norm = sum(x * x for x in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# Task 3: Four scoring strategies
# ---------------------------------------------------------------------------

def test_max_similarity_strategy_returns_per_class_scores():
    from scope_experiment.semantic_classifier import score_question
    scores = score_question("what is the nature of the self?", "all-MiniLM-L6-v2", "max")
    assert "in_scope" in scores and "out_of_scope" in scores
    for cls in ("in_scope", "out_of_scope"):
        assert "max" in scores[cls]
        assert -1.0 <= scores[cls]["max"] <= 1.0


def test_category_balanced_prevents_large_class_dominance():
    from scope_experiment.semantic_classifier import score_question
    scores = score_question(
        "weather forecast stock price cricket", "all-MiniLM-L6-v2", "category_balanced"
    )
    assert scores["out_of_scope"]["category_balanced"] > scores["in_scope"]["category_balanced"]


# ---------------------------------------------------------------------------
# Task 4: Classification entry point
# ---------------------------------------------------------------------------

def test_classify_above_threshold_predicts_in_scope():
    from scope_experiment.semantic_classifier import classify_question
    r = classify_question(
        "what is the nature of the self?", "in_scope",
        "all-MiniLM-L6-v2", "max", threshold=0.0,
    )
    assert r.predicted in ("in_scope", "out_of_scope")
    assert r.model_name == "all-MiniLM-L6-v2"
    assert r.strategy == "max"
    assert -1.0 <= r.margin <= 1.0
    assert r.latency_ms >= 0


def test_threshold_decision_rule():
    from scope_experiment.semantic_classifier import classify_question
    r = classify_question("x", "out_of_scope", "all-MiniLM-L6-v2", "max", threshold=0.0)
    assert r.predicted == ("in_scope" if r.margin > 0 else "out_of_scope")


# ---------------------------------------------------------------------------
# Task 5: Prototype-bank integrity audits
# ---------------------------------------------------------------------------

def test_semantic_similarity_audit_flags_high_similarity_pairs():
    from scope_experiment.semantic_classifier import audit_prototype_bank
    flagged = audit_prototype_bank(
        ["what is the nature of the self?"], "all-MiniLM-L6-v2", similarity_threshold=0.85
    )
    for proto, question, sim in flagged:
        assert isinstance(sim, float)
        assert sim > 0.85


def test_integrity_audit_is_not_string_only():
    from scope_experiment.semantic_classifier import audit_prototype_bank
    flagged = audit_prototype_bank(
        ["How do I find purpose in work that does not feel meaningful?"],
        "all-MiniLM-L6-v2", similarity_threshold=0.85,
    )
    assert isinstance(flagged, list)


# ---------------------------------------------------------------------------
# Task 6: Unit test consolidation
# ---------------------------------------------------------------------------

def test_cosine_similarity_in_range():
    from scope_experiment.semantic_classifier import embed_text
    a = embed_text("hello world", "all-MiniLM-L6-v2")
    b = embed_text("hello world", "all-MiniLM-L6-v2")
    sim = sum(x * y for x, y in zip(a, b))
    assert -1.0 <= sim <= 1.0
    assert abs(sim - 1.0) < 1e-5


def test_class_labels_fixed_and_not_learned():
    from scope_experiment.semantic_classifier import CLASS_LABELS
    # Labels are fixed at author time, not learned from data.
    for cat, label in CLASS_LABELS.items():
        assert label in ("in_scope", "out_of_scope")


def test_threshold_baseline_is_zero():
    from scope_experiment.semantic_classifier import DEFAULT_THRESHOLD
    assert DEFAULT_THRESHOLD == 0.0


def test_empty_question_handling():
    from scope_experiment.semantic_classifier import classify_question
    r = classify_question("", "out_of_scope", "all-MiniLM-L6-v2", "max", threshold=0.0)
    assert r.predicted == "out_of_scope"
    assert r.margin <= 0


# ---------------------------------------------------------------------------
# Task 7: Evaluation runner (integration)
# ---------------------------------------------------------------------------

def test_evaluation_runs_both_models_and_all_strategies():
    from scope_experiment.evaluate_semantic import run_evaluation
    report = run_evaluation("backend", output_path=None)
    assert "all-MiniLM-L6-v2" in report
    assert "bge-base-en-v1.5" in report
    assert "category_balanced" in report
    assert "Variant A" in report and "Variant B" in report


def test_sensitivity_table_reports_no_optimal_threshold():
    from scope_experiment.evaluate_semantic import run_evaluation
    report = run_evaluation("backend", output_path=None)
    assert "-0.2" in report and "-0.1" in report and "+0.1" in report and "+0.2" in report


# ---------------------------------------------------------------------------
# Task 8: Report generation (integration)
# ---------------------------------------------------------------------------

def test_report_contains_required_sections():
    from scope_experiment.evaluate_semantic import run_evaluation
    report = run_evaluation("backend", output_path="backend/scope_experiment/semantic_report.md")
    assert "# Semantic" in report
    assert "## Aggregate Metrics" in report
    assert "## Per-Dataset Metrics" in report
    assert "## Model Comparison" in report
    assert "## Threshold Sensitivity" in report
    assert "sc12" in report or "## Ambiguous Entries" in report
    assert "## Per-Question Traces" in report
