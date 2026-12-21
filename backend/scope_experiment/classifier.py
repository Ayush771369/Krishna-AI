"""Keyword-classification baseline for scope classification.

Isolated experiment — does not modify production code, does not integrate
with the /chat pipeline, and does not use embeddings, NLI, or LLMs.

Vocabulary is fixed per the approved experiment specification. No tuning
against the diagnostic benchmark is performed.
"""

import re
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ---------------------------------------------------------------------------
# Positive signals — explicit philosophical phrases (weight +1.0 each)
# ---------------------------------------------------------------------------
POSITIVE_PHRASES: List[str] = [
    "bhagavad gita",
    "bhagavad-gita",
    "action without attachment",
    "duty without attachment",
    "performing one's duty",
    "surrendering to",
    "taking refuge in",
    "nature of the self",
    "embodied self",
    "three gunas",
    "modes of material nature",
    "skillfulness in action",
    "yoga as skillfulness",
    "restless mind",
    "turbulent mind",
    "mind being a friend or enemy",
    "gates leading to self-destruction",
    "faith of embodied beings",
    "worshipping the source",
    "acts of sacrifice",
    "offering actions to",
    "dedicate all actions",
    "approaching a wise teacher",
    "knowledge as a means of overcoming ignorance",
    "prescribed duty",
    "avoiding action",
    "completely inactive",
    "great people should act as examples",
    "manifests himself in the world",
    "appears age after age",
    "qualities of a devotee",
    "not agitated by others",
    "qualities of knowledge",
    "humility and absence of pride",
    "transcend the three gunas",
    "individual souls in relation",
]

# Chapter.verse reference patterns (treated as a pattern, not a fixed list).
CHAPTER_VERSE_PATTERNS: List[re.Pattern] = [
    re.compile(r"\bchapter\s+\d+\s+verse\s+\d+\b", re.IGNORECASE),
    re.compile(r"\b\d+\.\d+\b"),
]

# ---------------------------------------------------------------------------
# Context-dependent single terms (weight +0.5 each, gated)
# These only count when at least one positive phrase has matched.
# ---------------------------------------------------------------------------
CONTEXT_TERMS: List[str] = [
    "krishna",
    "arjuna",
    "sanjaya",
    "dhritarashtra",
    "kurukshetra",
    "gita",
    "dharma",
    "karma",
    "soul",
    "meditation",
    "duty",
    "devotion",
    "surrender",
    "detachment",
    "attachment",
    "equanimity",
    "renunciation",
    "worship",
]

# ---------------------------------------------------------------------------
# Strong unrelated-intent phrases (weight -1.5 each)
# ---------------------------------------------------------------------------
NEGATIVE_PHRASES: List[str] = [
    "tattoo design",
    "tattoo of",
    "real estate investment",
    "invest in real estate",
    "chocolate calories",
    "calories in",
    "brand chocolate",
    "baby name",
    "numerolog",
    "fictional character",
    "detective story",
    "sidekick",
    "startup name",
    "tech startup",
    "kindle unlimited",
    "hardcover edition",
    "dress code",
    "temple visit",
    "migraine cure",
    "cure my migraine",
    "credit score",
    "weather forecast",
    "stock price",
    "prime minister",
    "population of",
    "smartphone camera",
    "recipe for",
    "fix a leaky faucet",
    "train a golden retriever",
    "apply for a us visa",
    "cricket world cup",
]

# Broad terms that are NOT unconditional vetoes (weight 0 in both variants).
BROAD_TERMS: List[str] = [
    "temple",
    "exercise",
    "meditation",
    "insomnia",
    "yoga",
    "chanting",
]

# Weights
POSITIVE_PHRASE_WEIGHT = 1.0
CONTEXT_TERM_WEIGHT = 0.5
NEGATIVE_PHRASE_WEIGHT = -1.5

THRESHOLD = 0.0  # score > 0 → in_scope


@dataclass
class ClassificationResult:
    """Result of classifying a single question."""

    question: str
    ground_truth: str  # "in_scope" or "out_of_scope"
    predicted: str  # "in_scope" or "out_of_scope"
    score: float
    matched_positive_phrases: List[str] = field(default_factory=list)
    matched_context_terms: List[str] = field(default_factory=list)
    matched_chapter_verse: List[str] = field(default_factory=list)
    matched_negative_phrases: List[str] = field(default_factory=list)
    veto_fired: bool = False
    variant: str = "A"  # "A" or "B"

    @property
    def correct(self) -> bool:
        return self.predicted == self.ground_truth

    @property
    def is_true_positive(self) -> bool:
        return self.ground_truth == "in_scope" and self.predicted == "in_scope"

    @property
    def is_true_negative(self) -> bool:
        return self.ground_truth == "out_of_scope" and self.predicted == "out_of_scope"

    @property
    def is_false_positive(self) -> bool:
        return self.ground_truth == "out_of_scope" and self.predicted == "in_scope"

    @property
    def is_false_negative(self) -> bool:
        return self.ground_truth == "in_scope" and self.predicted == "out_of_scope"


def _lower(text: str) -> str:
    return text.lower()


def _matches_phrase(text_lower: str, phrase: str) -> bool:
    """Case-insensitive substring match for a phrase."""
    return phrase in text_lower


def _matches_chapter_verse(text: str) -> List[str]:
    """Find chapter.verse reference patterns in the original text."""
    matches: List[str] = []
    for pattern in CHAPTER_VERSE_PATTERNS:
        for m in pattern.finditer(text):
            matches.append(m.group(0))
    return matches


def _count_context_terms(text_lower: str) -> List[str]:
    """Return context-dependent terms found in the text."""
    found: List[str] = []
    for term in CONTEXT_TERMS:
        if term in text_lower:
            found.append(term)
    return found


def score_question(
    question: str,
    variant: str = "A",
) -> ClassificationResult:
    """Score and classify a single question.

    Args:
        question: The raw question text.
        variant: "A" for weighted additive scoring; "B" for scoring with
            strong-intent veto.

    Returns:
        A ClassificationResult with score, matched terms, and prediction.
    """
    text_lower = _lower(question)

    # Match explicit positive phrases.
    matched_phrases: List[str] = [
        p for p in POSITIVE_PHRASES if _matches_phrase(text_lower, p)
    ]

    # Match chapter.verse patterns.
    matched_cv = _matches_chapter_verse(question)

    # Combine all positive-phrase matches.
    all_positive_matches = matched_phrases + matched_cv
    phrase_count = len(all_positive_matches)

    # Context-dependent terms: only count if at least one positive phrase matched.
    matched_context: List[str] = []
    if phrase_count > 0:
        matched_context = _count_context_terms(text_lower)

    # Match negative phrases.
    matched_negative: List[str] = [
        n for n in NEGATIVE_PHRASES if _matches_phrase(text_lower, n)
    ]

    # Compute score.
    score = 0.0
    score += POSITIVE_PHRASE_WEIGHT * phrase_count
    score += CONTEXT_TERM_WEIGHT * len(matched_context)
    score += NEGATIVE_PHRASE_WEIGHT * len(matched_negative)

    # Variant B: strong-intent veto.
    veto_fired = False
    if variant == "B" and len(matched_negative) > 0:
        veto_fired = True
        predicted = "out_of_scope"
    else:
        predicted = "in_scope" if score > THRESHOLD else "out_of_scope"

    return ClassificationResult(
        question=question,
        ground_truth="",  # set by caller
        predicted=predicted,
        score=score,
        matched_positive_phrases=matched_phrases,
        matched_context_terms=matched_context,
        matched_chapter_verse=matched_cv,
        matched_negative_phrases=matched_negative,
        veto_fired=veto_fired,
        variant=variant,
    )


def classify_question(
    question: str,
    ground_truth: str,
    variant: str = "A",
) -> ClassificationResult:
    """Classify a question with ground truth attached."""
    result = score_question(question, variant=variant)
    result.ground_truth = ground_truth
    return result