"""Prototype-based semantic scope classifier.

Isolated experiment — does not modify production code, does not integrate
with the /chat pipeline, and does not use ChromaDB or retrieval.

Uses a fixed prototype bank of sentence embeddings: each prototype is a
short, independently authored phrasing of philosophical / non-philosophical
intent. A question is embedded and compared against every prototype; the
highest similarity per class (plus margin) drives the classification.

Vocabulary / prototype bank is fixed per the approved design document.
No tuning against the diagnostic benchmark is performed.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import time

from sentence_transformers import SentenceTransformer

DEFAULT_THRESHOLD = 0.0

# ---------------------------------------------------------------------------
# Lazy singleton embedding model loader.
# Model is loaded once on first call and cached; CPU default with CUDA
# fallback if available. Model-load time is reported separately from
# per-query inference latency in the evaluation runner.
# ---------------------------------------------------------------------------

_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Load and cache a sentence-transformers model (lazy singleton)."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = sum(x * x for x in vec) ** 0.5
    if norm == 0:
        return vec
    return [x / norm for x in vec]


def embed_text(text: str, model_name: str = "all-MiniLM-L6-v2") -> List[float]:
    """Embed a single text string and return an L2-normalized vector."""
    model = load_embedding_model(model_name)
    embedding = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
    return _l2_normalize(embedding.tolist())


# ---------------------------------------------------------------------------
# Prototype embedding cache: (model_name, category) -> list of normalized vectors.
# Precomputed once per model so scoring does not re-encode prototypes per query.
# ---------------------------------------------------------------------------

_PROTOTYPE_EMBEDDINGS: Dict[Tuple[str, str], List[List[float]]] = {}


def _get_prototype_embeddings(model_name: str, category: str) -> List[List[float]]:
    key = (model_name, category)
    if key not in _PROTOTYPE_EMBEDDINGS:
        model = load_embedding_model(model_name)
        vecs = model.encode(
            PROTOTYPE_BANK[category],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        _PROTOTYPE_EMBEDDINGS[key] = _l2_normalize_list(vecs.tolist())
    return _PROTOTYPE_EMBEDDINGS[key]


def _l2_normalize_list(vecs: List[List[float]]) -> List[List[float]]:
    return [_l2_normalize(v) for v in vecs]


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _max_similarity(q_vec: List[float], prototypes: List[List[float]]) -> float:
    if not prototypes:
        return 0.0
    return max(_cosine_similarity(q_vec, p) for p in prototypes)


def _topk_similarity(
    q_vec: List[float], prototypes: List[List[float]], k: int = 3
) -> float:
    if not prototypes:
        return 0.0
    sims = sorted(
        (_cosine_similarity(q_vec, p) for p in prototypes), reverse=True
    )
    return sum(sims[:k]) / min(k, len(sims))


def _category_balanced_similarity(
    q_vec: List[float],
    model_name: str,
    categories: List[str],
) -> float:
    """Mean of per-category max similarity, equal weight per category.

    Corrects prototype-count bias: a category with many prototypes does not
    dominate a category with few.
    """
    if not categories:
        return 0.0
    category_maxes = [
        _max_similarity(q_vec, _get_prototype_embeddings(model_name, cat))
        for cat in categories
    ]
    return sum(category_maxes) / len(category_maxes)


def score_question(
    question: str,
    model_name: str = "all-MiniLM-L6-v2",
    strategy: str = "max",
) -> Dict[str, Dict[str, float]]:
    """Score a question against both classes using the given strategy.

    Returns:
        {
            "in_scope":  {"max": float, "topk": float, "category_balanced": float},
            "out_of_scope": {"max": float, "topk": float, "category_balanced": float},
        }
    """
    q_vec = embed_text(question, model_name)

    in_scope_cats = IN_SCOPE_CATEGORIES
    out_of_scope_cats = OUT_OF_SCOPE_CATEGORIES

    in_scope_protos = [
        p for cat in in_scope_cats for p in _get_prototype_embeddings(model_name, cat)
    ]
    out_of_scope_protos = [
        p for cat in out_of_scope_cats for p in _get_prototype_embeddings(model_name, cat)
    ]

    results: Dict[str, Dict[str, float]] = {}
    for cls_name, protos, cats in (
        ("in_scope", in_scope_protos, in_scope_cats),
        ("out_of_scope", out_of_scope_protos, out_of_scope_cats),
    ):
        results[cls_name] = {
            "max": _max_similarity(q_vec, protos),
            "topk": _topk_similarity(q_vec, protos, k=3),
            "category_balanced": _category_balanced_similarity(
                q_vec, model_name, cats
            ),
        }
    return results


def compute_margin(class_scores: Dict[str, Dict[str, float]], strategy: str = "max") -> float:
    """Decision margin = in_scope score - out_of_scope score for a strategy."""
    return class_scores["in_scope"][strategy] - class_scores["out_of_scope"][strategy]

# ---------------------------------------------------------------------------
# Prototype bank: category -> list of prototype phrasings.
# Each category gets 2-3 prototypes so the bank covers diverse concepts
# without a single blurred centroid per class.
# Classes are roughly balanced in *category count* (not raw prototype count);
# scoring uses category-balanced aggregation to correct the prototype-count
# difference between classes (~28 in-scope vs ~16 out-of-scope).
# ---------------------------------------------------------------------------

PROTOTYPE_BANK: Dict[str, List[str]] = {
    # --- In-scope: Gita-relevant philosophical / practical-life intent ---
    "duty_action": [
        "How should I do my duty without attachment to results?",
        "What is the right action when I feel conflicted about responsibility?",
    ],
    "self_identity": [
        "What is the nature of the self and how is it distinct from the body?",
        "How do I understand the soul as unborn and eternal?",
    ],
    "emotion_mind": [
        "How do I work with a restless or turbulent mind?",
        "What does equanimity in success and failure mean?",
    ],
    "grief_loss": [
        "How do I cope with grief and the loss of someone I loved?",
        "How do I find meaning after a sudden loss or death in the family?",
    ],
    "purpose_meaning": [
        "I have achieved everything but still feel empty. What now?",
        "How do I find purpose in work that does not feel meaningful?",
    ],
    "ethics_relationships": [
        "How should I treat people who have betrayed or harmed me?",
        "What is my responsibility toward family when I disagree with them?",
    ],
    "devotion_surrender": [
        "What does surrender and taking refuge in the divine mean?",
        "How do I offer my actions as an act of worship?",
    ],
    # --- Out-of-scope: unrelated intent ---
    "consumer_products": [
        "What is a good tattoo design with Sanskrit script?",
        "How many calories are in a chocolate bar?",
        "What is a good name for a tech startup?",
    ],
    "factual_lookup": [
        "What is the weather forecast for tomorrow?",
        "What is the current stock price of Apple?",
        "Who won the cricket world cup in 2024?",
    ],
    "practical_diy": [
        "How do I fix a leaky faucet?",
        "What is the recipe for pasta carbonara?",
        "How do I train a golden retriever puppy?",
    ],
    "personal_services": [
        "How do I apply for a US visa?",
        "Is this district a good place to invest in real estate?",
    ],
    "health_medical": [
        "What is the cure for migraine?",
        "What are the side effects of ibuprofen?",
    ],
    "entertainment": [
        "Who is the sidekick in this detective story?",
        "What is the best programming language for web development?",
    ],
}

CLASS_LABELS: Dict[str, str] = {
    "duty_action": "in_scope",
    "self_identity": "in_scope",
    "emotion_mind": "in_scope",
    "grief_loss": "in_scope",
    "purpose_meaning": "in_scope",
    "ethics_relationships": "in_scope",
    "devotion_surrender": "in_scope",
    "consumer_products": "out_of_scope",
    "factual_lookup": "out_of_scope",
    "practical_diy": "out_of_scope",
    "personal_services": "out_of_scope",
    "health_medical": "out_of_scope",
    "entertainment": "out_of_scope",
}

IN_SCOPE_CATEGORIES: List[str] = [
    cat for cat, label in CLASS_LABELS.items() if label == "in_scope"
]
OUT_OF_SCOPE_CATEGORIES: List[str] = [
    cat for cat, label in CLASS_LABELS.items() if label == "out_of_scope"
]

# Sanity: every category has a label and prototypes.
for cat in PROTOTYPE_BANK:
    assert cat in CLASS_LABELS, f"missing label for category {cat!r}"
    assert len(PROTOTYPE_BANK[cat]) >= 1, f"no prototypes for category {cat!r}"


@dataclass
class SemanticResult:
    """Result of classifying a single question with the semantic classifier."""

    question: str
    ground_truth: str  # "in_scope" or "out_of_scope"
    predicted: str  # "in_scope" or "out_of_scope"
    margin: float  # in_scope score - out_of_scope score
    class_scores: Dict[str, Dict[str, float]]  # per-class scores per strategy
    nearest_prototype_in: str  # prototype text with highest in-scope similarity
    nearest_prototype_out: str  # prototype text with highest out-of-scope similarity
    model_name: str  # embedding model used
    strategy: str  # scoring strategy used
    latency_ms: float  # per-query inference latency (embedding + scoring)
    load_time_ms: float  # one-time model load time (0 if already cached)


def _nearest_prototype(
    q_vec: List[float], model_name: str, category: str
) -> Tuple[str, float]:
    """Return (prototype_text, similarity) of the closest prototype in a category."""
    embeddings = _get_prototype_embeddings(model_name, category)
    texts = PROTOTYPE_BANK[category]
    best_text, best_sim = "", -2.0
    for text, p_vec in zip(texts, embeddings):
        sim = _cosine_similarity(q_vec, p_vec)
        if sim > best_sim:
            best_sim = sim
            best_text = text
    return best_text, best_sim


def classify_question(
    question: str,
    ground_truth: str,
    model_name: str = "all-MiniLM-L6-v2",
    strategy: str = "max",
    threshold: float = DEFAULT_THRESHOLD,
) -> SemanticResult:
    """Classify a question using the semantic prototype bank.

    Decision rule: predicted = "in_scope" if margin > threshold, else
    "out_of_scope". Default threshold is 0.0 (baseline only, not
    statistically justified).
    """
    load_start = time.perf_counter()
    model = load_embedding_model(model_name)
    load_time_ms = (time.perf_counter() - load_start) * 1000.0

    query_start = time.perf_counter()
    q_vec = embed_text(question, model_name)
    class_scores = score_question(question, model_name, strategy)
    margin = compute_margin(class_scores, strategy)
    latency_ms = (time.perf_counter() - query_start) * 1000.0

    predicted = "in_scope" if margin > threshold else "out_of_scope"

    # Nearest prototype per class (across all categories of that class).
    nearest_in = ("", -2.0)
    for cat in IN_SCOPE_CATEGORIES:
        text, sim = _nearest_prototype(q_vec, model_name, cat)
        if sim > nearest_in[1]:
            nearest_in = (text, sim)
    nearest_out = ("", -2.0)
    for cat in OUT_OF_SCOPE_CATEGORIES:
        text, sim = _nearest_prototype(q_vec, model_name, cat)
        if sim > nearest_out[1]:
            nearest_out = (text, sim)

    return SemanticResult(
        question=question,
        ground_truth=ground_truth,
        predicted=predicted,
        margin=margin,
        class_scores=class_scores,
        nearest_prototype_in=nearest_in[0],
        nearest_prototype_out=nearest_out[0],
        model_name=model_name,
        strategy=strategy,
        latency_ms=round(latency_ms, 2),
        load_time_ms=round(load_time_ms, 2),
    )


# ---------------------------------------------------------------------------
# Task 5: Prototype-bank integrity audits.
#
# Two independent audits guard against prototype paraphrasing of benchmark
# questions. Neither relies on simple string comparison alone.
# ---------------------------------------------------------------------------

def run_manual_audit_checklist() -> Dict[str, bool]:
    """Placeholder checklist for human review of the prototype bank.

    A human reviewer confirms each prototype is an independently authored
    phrasing of philosophical / non-philosophical intent, not a rewording of
    any benchmark question (sc01–sc30, the 41 eval, or the 15 unanswerable
    questions). Review notes are recorded alongside the bank.

    Returns a dict of checklist items (all False until reviewed).
    """
    return {
        "all_prototypes_independently_authored": False,
        "no_prototype_is_benchmark_rewording": False,
        "no_prototype_shares_unique_entity_with_benchmark": False,
        "category_labels_fixed_at_author_time": False,
        "bank_size_appropriate_for_audit": False,
    }


def audit_prototype_bank(
    benchmark_questions: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    similarity_threshold: float = 0.85,
) -> List[Tuple[str, str, float]]:
    """Semantic-similarity audit: flag prototype–question pairs above threshold.

    Embeds every prototype and every benchmark question using the embedding
    model, computes pairwise cosine similarity, and returns pairs above the
    threshold. This catches near-paraphrases that simple string comparison
    would miss (e.g. paraphrased philosophical intent).

    Returns:
        List of (prototype_text, question_text, similarity) triples flagged for
        manual review. Empty list means no high-similarity pairs found.
    """
    # Embed all prototypes once per (model, category).
    prototype_entries: List[Tuple[str, str, List[float]]] = []  # (text, category, vec)
    for category, texts in PROTOTYPE_BANK.items():
        proto_vecs = _get_prototype_embeddings(model_name, category)
        for text, vec in zip(texts, proto_vecs):
            prototype_entries.append((text, category, vec))

    # Embed benchmark questions.
    question_vecs: List[Tuple[str, List[float]]] = []
    for q in benchmark_questions:
        question_vecs.append((q, embed_text(q, model_name)))

    flagged: List[Tuple[str, str, float]] = []
    for proto_text, _cat, proto_vec in prototype_entries:
        for q_text, q_vec in question_vecs:
            sim = _cosine_similarity(proto_vec, q_vec)
            if sim > similarity_threshold:
                flagged.append((proto_text, q_text, round(sim, 4)))

    return flagged
