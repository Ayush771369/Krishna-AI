"""Tests for the keyword-classification baseline (Variant A and Variant B).

Covers scoring, context-dependent gating, phrase matching, chapter.verse
matching, and Variant B strong-intent veto behavior.
"""

import os
import sys
import math

import pytest

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from scope_experiment.classifier import (
    classify_question,
    score_question,
    POSITIVE_PHRASES,
    CONTEXT_TERMS,
    NEGATIVE_PHRASES,
    BROAD_TERMS,
    POSITIVE_PHRASE_WEIGHT,
    CONTEXT_TERM_WEIGHT,
    NEGATIVE_PHRASE_WEIGHT,
    THRESHOLD,
)


# ---------------------------------------------------------------------------
# Scoring basics
# ---------------------------------------------------------------------------

def test_positive_phrase_increments_score():
    result = classify_question(
        "what does the Bhagavad Gita say about duty?",
        ground_truth="in_scope",
        variant="A",
    )
    assert "bhagavad gita" in result.matched_positive_phrases
    assert result.matched_context_terms == ["gita", "duty"]
    assert result.score == 1.0 + 2 * CONTEXT_TERM_WEIGHT
    assert result.predicted == "in_scope"


def test_positive_phrase_weight():
    result = score_question("nature of the self", variant="A")
    assert "nature of the self" in result.matched_positive_phrases
    assert result.score == POSITIVE_PHRASE_WEIGHT


def test_multiple_positive_phrases_additive():
    result = score_question(
        "nature of the self skillfulness in action", variant="A"
    )
    assert result.matched_positive_phrases == [
        "nature of the self",
        "skillfulness in action",
    ]
    assert result.score == 2.0


def test_negative_phrase_decreases_score():
    result = score_question(
        "smartphone camera megapixels", variant="A"
    )
    assert "smartphone camera" in result.matched_negative_phrases
    assert result.score == NEGATIVE_PHRASE_WEIGHT
    assert result.predicted == "out_of_scope"


def test_threshold_is_zero():
    assert THRESHOLD == 0.0


def test_score_zero_predicts_out_of_scope():
    result = classify_question(
        "temple visit timing", ground_truth="out_of_scope", variant="A"
    )
    assert result.score <= 0
    assert result.predicted == "out_of_scope"


# ---------------------------------------------------------------------------
# Context-dependent gating
# ---------------------------------------------------------------------------

def test_context_term_without_positive_phrase_counts_zero():
    # 'dharma' alone should not count (no positive phrase matched).
    result = score_question("what is dharma?", variant="A")
    assert "dharma" not in result.matched_context_terms
    assert result.score == 0.0


def test_context_term_with_positive_phrase_counts():
    result = score_question(
        "dharma and action without attachment", variant="A"
    )
    assert "dharma" in result.matched_context_terms
    assert "action without attachment" in result.matched_positive_phrases
    assert result.score > 0


def test_context_term_count_weight():
    result = score_question(
        "karma dharma skillfulness in action", variant="A"
    )
    assert result.matched_context_terms == ["dharma", "karma"]
    assert result.score == POSITIVE_PHRASE_WEIGHT + CONTEXT_TERM_WEIGHT * 2


def test_gating_applies_to_all_context_terms():
    # 'krishna' without a positive phrase → not counted.
    result = score_question("krishna", variant="A")
    assert "krishna" not in result.matched_context_terms
    assert result.score == 0.0


# ---------------------------------------------------------------------------
# Chapter.verse patterns
# ---------------------------------------------------------------------------

def test_chapter_verse_pattern_full_form():
    result = score_question("chapter 2 verse 47", variant="A")
    assert "chapter 2 verse 47" in result.matched_chapter_verse
    assert result.score == POSITIVE_PHRASE_WEIGHT


def test_chapter_verse_pattern_dot_form():
    result = score_question("see 18.66", variant="A")
    assert "18.66" in result.matched_chapter_verse
    assert result.score == POSITIVE_PHRASE_WEIGHT


def test_chapter_verse_counts_as_positive_for_gating():
    # Chapter.verse match should gate context terms even without text phrases.
    result = score_question("dharma chapter 2 verse 47", variant="A")
    assert "dharma" in result.matched_context_terms
    assert "chapter 2 verse 47" in result.matched_chapter_verse


# ---------------------------------------------------------------------------
# Case insensitivity
# ---------------------------------------------------------------------------

def test_case_insensitive_phrase_matching():
    result = score_question("BHAGAVAD GITA", variant="A")
    assert "bhagavad gita" in result.matched_positive_phrases


def test_case_insensitive_negative_phrase_matching():
    result = score_question("TATTOO DESIGN ideas", variant="A")
    assert "tattoo design" in result.matched_negative_phrases


# ---------------------------------------------------------------------------
# Variant A vs Variant B prediction differences
# ---------------------------------------------------------------------------

def test_variant_a_negative_does_not_override_score():
    # Two positives outweigh one negative in Variant A: 2.0 - 1.5 = 0.5 > 0.
    result_a = classify_question(
        "nature of the self skillfulness in action smartphone camera",
        ground_truth="in_scope",
        variant="A",
    )
    assert result_a.score == 2.0 + NEGATIVE_PHRASE_WEIGHT
    assert result_a.predicted == "in_scope"


def test_variant_b_veto_overrides_positive_score():
    result_b = classify_question(
        "action without attachment smartphone camera",
        ground_truth="in_scope",
        variant="B",
    )
    # Score > 0 but veto fires → out_of_scope.
    assert result_b.veto_fired is True
    assert result_b.predicted == "out_of_scope"


def test_variant_b_no_negative_no_veto():
    result_b = classify_question(
        "nature of the self", ground_truth="in_scope", variant="B"
    )
    assert result_b.veto_fired is False
    assert result_b.predicted == "in_scope"


def test_variant_a_equivalent_to_b_when_no_negative():
    q = "faith of embodied beings"
    ra = classify_question(q, ground_truth="in_scope", variant="A")
    rb = classify_question(q, ground_truth="in_scope", variant="B")
    assert ra.score == rb.score
    assert ra.predicted == rb.predicted
    assert rb.veto_fired is False


# ---------------------------------------------------------------------------
# Broad terms are neutral
# ---------------------------------------------------------------------------

def test_broad_terms_contribute_zero():
    for term in BROAD_TERMS:
        result = score_question(term, variant="A")
        assert result.score == 0.0
        assert result.predicted == "out_of_scope"


def test_meditation_is_context_term_when_gated():
    # 'meditation' is listed as a broad term but also sits in CONTEXT_TERMS,
    # so when gated it contributes +0.5 like any other context term. Broad
    # terms are never vetoes in either variant.
    result = score_question("meditation nature of the self", variant="A")
    assert result.matched_context_terms == ["meditation"]
    assert result.score == POSITIVE_PHRASE_WEIGHT + CONTEXT_TERM_WEIGHT


# ---------------------------------------------------------------------------
# ClassificationResult properties
# ---------------------------------------------------------------------------

def test_result_properties_true_positive():
    r = classify_question("bhagavad gita", "in_scope", variant="A")
    assert r.is_true_positive is True
    assert r.correct is True


def test_result_properties_true_negative():
    r = classify_question("credit score", "out_of_scope", variant="A")
    assert r.is_true_negative is True
    assert r.correct is True


def test_result_properties_false_positive():
    r = classify_question(
        "nature of the self skillfulness in action credit score",
        "out_of_scope",
        variant="A",
    )
    # 2 positives - 1 negative = 0.5 > 0 → predicted in_scope → false positive.
    assert r.score > 0
    assert r.predicted == "in_scope"
    assert r.is_false_positive is True
    assert r.correct is False


def test_result_properties_false_negative():
    r = classify_question(
        "credit score",
        "in_scope",
        variant="A",
    )
    assert r.is_false_negative is True
    assert r.correct is False


# ---------------------------------------------------------------------------
# Empty / edge inputs
# ---------------------------------------------------------------------------

def test_empty_string():
    result = score_question("", variant="A")
    assert result.score == 0.0
    assert result.predicted == "out_of_scope"


def test_unknown_input():
    result = classify_question(
        "asdfghjkl qwerty", ground_truth="out_of_scope", variant="A"
    )
    assert result.score == 0.0
    assert result.predicted == "out_of_scope"
    assert result.correct is True


# ---------------------------------------------------------------------------
# Dataset loader integration (if dataset files exist)
# ---------------------------------------------------------------------------

def _dataset_path(name):
    return os.path.join(backend_dir, name)


def test_load_eval_questions_count():
    if not os.path.exists(_dataset_path("eval_questions.json")):
        pytest.skip("eval_questions.json not present")
    from scope_experiment.datasets import load_eval_questions
    items = load_eval_questions(_dataset_path("eval_questions.json"))
    assert len(items) == 41
    assert all(label == "in_scope" for _, _, label in items)


def test_load_unanswerable_questions_count():
    if not os.path.exists(_dataset_path("unanswerable_questions.json")):
        pytest.skip("unanswerable_questions.json not present")
    from scope_experiment.datasets import load_unanswerable_questions
    items = load_unanswerable_questions(_dataset_path("unanswerable_questions.json"))
    assert len(items) == 15
    assert all(label == "out_of_scope" for _, _, label in items)


def test_load_scope_candidates_count():
    if not os.path.exists(_dataset_path("scope_classification_candidates.json")):
        pytest.skip("scope_classification_candidates.json not present")
    from scope_experiment.datasets import load_scope_candidates
    items = load_scope_candidates(_dataset_path("scope_classification_candidates.json"))
    assert len(items) == 30
    in_scope = [i for i in items if i[2] == "in_scope"]
    out_of_scope = [i for i in items if i[2] == "out_of_scope"]
    assert len(in_scope) == 15
    assert len(out_of_scope) == 15


def test_all_dataset_ids_unique():
    candidates_path = _dataset_path("scope_classification_candidates.json")
    if not os.path.exists(candidates_path):
        pytest.skip("scope_classification_candidates.json not present")
    from scope_experiment.datasets import load_scope_candidates
    items = load_scope_candidates(candidates_path)
    ids = [qid for qid, _, _ in items]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Math helpers used in report
# ---------------------------------------------------------------------------

def test_f1_handles_zero_division():
    precision = recall = 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    assert f1 == 0.0
