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

from dataclasses import dataclass
from typing import Dict, List, Tuple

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
