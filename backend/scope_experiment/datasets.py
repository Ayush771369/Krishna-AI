"""Loaders for the three evaluation datasets used in the scope experiment.

Reads only — does not modify any dataset file.
"""

import json
import os
from typing import List, Tuple


def load_eval_questions(path: str) -> List[Tuple[str, str, str]]:
    """Load eval_questions.json — all 41 are in_scope ground truth.

    Returns list of (id, question, "in_scope").
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [(item["id"], item["question"], "in_scope") for item in data]


def load_unanswerable_questions(path: str) -> List[Tuple[str, str, str]]:
    """Load unanswerable_questions.json — all 15 are out_of_scope ground truth.

    Returns list of (id, question, "out_of_scope").
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [(item["id"], item["question"], "out_of_scope") for item in data]


def load_scope_candidates(path: str) -> List[Tuple[str, str, str]]:
    """Load scope_classification_candidates.json — mixed ground truth.

    Returns list of (id, question, expected_scope_label).
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        (item["id"], item["question"], item["expected_scope_label"])
        for item in data
    ]


def load_all_datasets(backend_dir: str) -> List[Tuple[str, str, str]]:
    """Load all three datasets and return combined list of (id, question, label).

    Also returns a mapping from id → dataset name for reporting.
    """
    items: List[Tuple[str, str, str]] = []
    dataset_of: dict = {}

    eval_path = os.path.join(backend_dir, "eval_questions.json")
    for qid, q, label in load_eval_questions(eval_path):
        items.append((qid, q, label))
        dataset_of[qid] = "eval_questions"

    unans_path = os.path.join(backend_dir, "unanswerable_questions.json")
    for qid, q, label in load_unanswerable_questions(unans_path):
        items.append((qid, q, label))
        dataset_of[qid] = "unanswerable_questions"

    cand_path = os.path.join(backend_dir, "scope_classification_candidates.json")
    for qid, q, label in load_scope_candidates(cand_path):
        items.append((qid, q, label))
        dataset_of[qid] = "scope_classification_candidates"

    return items, dataset_of