"""Evaluation runner for the two keyword-classification variants.

Computes aggregate metrics, per-dataset metrics, confusion matrices, and
per-question traces for both Variant A and Variant B.

Outputs a markdown report to backend/scope_experiment/report.md.
"""

import os
from typing import List, Tuple, Dict, Any

from .classifier import classify_question, ClassificationResult
from .datasets import load_all_datasets


def _metrics(results: List[ClassificationResult]) -> Dict[str, Any]:
    """Compute all metrics for a list of results."""
    tp = sum(1 for r in results if r.is_true_positive)
    tn = sum(1 for r in results if r.is_true_negative)
    fp = sum(1 for r in results if r.is_false_positive)
    fn = sum(1 for r in results if r.is_false_negative)
    total = len(results)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / total if total > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    balanced_accuracy = (recall + specificity) / 2

    # Macro F1: F1 for in_scope and F1 for out_of_scope.
    f1_in = f1
    precision_out = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_out = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_out = (
        2 * precision_out * recall_out / (precision_out + recall_out)
        if (precision_out + recall_out) > 0
        else 0.0
    )
    macro_f1 = (f1_in + f1_out) / 2

    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": {
            "true_in_scope_predicted_in_scope": tp,
            "true_in_scope_predicted_out_of_scope": fn,
            "true_out_of_scope_predicted_in_scope": fp,
            "true_out_of_scope_predicted_out_of_scope": tn,
        },
    }


def _format_metrics(m: Dict[str, Any], title: str) -> str:
    lines = [
        f"## {title}",
        "",
        f"- Total questions: {m['total']}",
        f"- True positives (in_scope correctly predicted): {m['tp']}",
        f"- True negatives (out_of_scope correctly predicted): {m['tn']}",
        f"- False positives (out_of_scope → in_scope): {m['fp']}",
        f"- False negatives (in_scope → out_of_scope): {m['fn']}",
        f"- Precision (in_scope): {m['precision']:.4f}",
        f"- Recall (in_scope): {m['recall']:.4f}",
        f"- F1 (in_scope): {m['f1']:.4f}",
        f"- Accuracy: {m['accuracy']:.4f}",
        f"- Specificity (out_of_scope): {m['specificity']:.4f}",
        f"- False-positive rate: {m['fpr']:.4f}",
        f"- False-negative rate: {m['fnr']:.4f}",
        f"- Balanced accuracy: {m['balanced_accuracy']:.4f}",
        f"- Macro F1: {m['macro_f1']:.4f}",
        "",
        "### Confusion matrix",
        "",
        "| | Predicted in_scope | Predicted out_of_scope |",
        "|---|---|---|",
        f"| Actual in_scope | {m['confusion_matrix']['true_in_scope_predicted_in_scope']} | {m['confusion_matrix']['true_in_scope_predicted_out_of_scope']} |",
        f"| Actual out_of_scope | {m['confusion_matrix']['true_out_of_scope_predicted_in_scope']} | {m['confusion_matrix']['true_out_of_scope_predicted_out_of_scope']} |",
        "",
    ]
    return "\n".join(lines)


def _format_trace(results: List[ClassificationResult], variant: str) -> str:
    lines = [f"### Per-question trace — Variant {variant}", ""]
    lines.append(
        "| Question | Ground truth | Predicted | Score | Veto | Matched positive phrases | Matched negative phrases | Reason |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|---|"
    )
    for r in results:
        q_short = r.question.replace("|", "\\|")
        pos = "; ".join(r.matched_positive_phrases) or "—"
        neg = "; ".join(r.matched_negative_phrases) or "—"
        cv = "; ".join(r.matched_chapter_verse) or "—"
        all_pos = (pos + ("; " + cv if cv != "—" else "")).strip("; ")
        if all_pos == "—" and cv != "—":
            all_pos = cv
        reason_parts = []
        if r.veto_fired:
            reason_parts.append("strong-intent veto fired")
        if r.score > 0:
            reason_parts.append(f"score {r.score:.2f} > 0")
        else:
            reason_parts.append(f"score {r.score:.2f} <= 0")
        reason = "; ".join(reason_parts)
        lines.append(
            f"| {r.question[:60]} | {r.ground_truth} | {r.predicted} | {r.score:.2f} | "
            f"{'yes' if r.veto_fired else 'no'} | {pos} | {neg} | {reason} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    backend_dir: str,
    output_path: str = None,
) -> str:
    """Run both variants on all datasets and write a markdown report.

    Returns the report as a string and also writes it to output_path if given.
    """
    items, dataset_of = load_all_datasets(backend_dir)

    # Separate clean examples from hard candidates.
    clean_items = [
        (qid, q, label)
        for qid, q, label in items
        if dataset_of[qid] in ("eval_questions", "unanswerable_questions")
    ]
    hard_items = [
        (qid, q, label)
        for qid, q, label in items
        if dataset_of[qid] == "scope_classification_candidates"
    ]

    # Ambiguous flagged entries.
    ambiguous_ids = {"sc12", "sc22", "sc25"}

    report_lines: List[str] = []
    report_lines.append("# Keyword-Classification Baseline — Evaluation Report")
    report_lines.append("")
    report_lines.append(
        "Isolated diagnostic experiment. No production code modified. "
        "No embeddings, NLI, or LLM classification used."
    )
    report_lines.append("")
    report_lines.append(
        "The 86-question collection is a fixed diagnostic benchmark "
        "(examples have influenced vocabulary design), not an independent "
        "held-out test set."
    )
    report_lines.append("")
    report_lines.append("## Variants")
    report_lines.append("")
    report_lines.append(
        "- **Variant A**: Weighted additive scoring. Positive phrases (+1.0), "
        "context-dependent terms (+0.5, gated — require ≥1 positive phrase), "
        "strong unrelated-intent phrases (−1.5). Threshold: score > 0 → in_scope."
    )
    report_lines.append(
        "- **Variant B**: Same as Variant A, plus a strong-intent veto: if any "
        "strong unrelated-intent phrase matches, the question is classified "
        "out_of_scope regardless of score. Intentionally aggressive diagnostic "
        "baseline, not proposed production behaviour."
    )
    report_lines.append("")

    # Run both variants on all items.
    all_results_a: List[ClassificationResult] = []
    all_results_b: List[ClassificationResult] = []

    for qid, q, label in items:
        ra = classify_question(q, label, variant="A")
        rb = classify_question(q, label, variant="B")
        all_results_a.append(ra)
        all_results_b.append(rb)

    # Aggregate metrics.
    agg_a = _metrics(all_results_a)
    agg_b = _metrics(all_results_b)

    report_lines.append("## Aggregate Metrics (all 86 questions)")
    report_lines.append("")
    report_lines.append(_format_metrics(agg_a, "Variant A — Aggregate"))
    report_lines.append(_format_metrics(agg_b, "Variant B — Aggregate"))

    # Per-dataset metrics.
    report_lines.append("## Per-Dataset Metrics")
    report_lines.append("")

    for dataset_name, subset_items in [
        ("eval_questions (41 clean in_scope)", clean_items[:41]),
        ("unanswerable_questions (15 clean out_of_scope)", clean_items[41:]),
        ("scope_candidates in_scope (sc01–sc15)", [i for i in hard_items if i[2] == "in_scope"]),
        ("scope_candidates out_of_scope (sc16–sc30)", [i for i in hard_items if i[2] == "out_of_scope"]),
    ]:
        res_a = [classify_question(q, l, variant="A") for _, q, l in subset_items]
        res_b = [classify_question(q, l, variant="B") for _, q, l in subset_items]
        m_a = _metrics(res_a)
        m_b = _metrics(res_b)
        report_lines.append(f"### {dataset_name}")
        report_lines.append("")
        report_lines.append(
            f"Variant A — P:{m_a['precision']:.3f} R:{m_a['recall']:.3f} "
            f"F1:{m_a['f1']:.3f} Acc:{m_a['accuracy']:.3f} "
            f"TP:{m_a['tp']} TN:{m_a['tn']} FP:{m_a['fp']} FN:{m_a['fn']}"
        )
        report_lines.append(
            f"Variant B — P:{m_b['precision']:.3f} R:{m_b['recall']:.3f} "
            f"F1:{m_b['f1']:.3f} Acc:{m_b['accuracy']:.3f} "
            f"TP:{m_b['tp']} TN:{m_b['tn']} FP:{m_b['fp']} FN:{m_b['fn']}"
        )
        report_lines.append("")

    # Ambiguous entries individually.
    report_lines.append("## Ambiguous Entries (sc12, sc22, sc25) — Individual Results")
    report_lines.append("")
    for qid, q, label in items:
        if qid in ambiguous_ids:
            ra = classify_question(q, label, variant="A")
            rb = classify_question(q, label, variant="B")
            report_lines.append(f"### {qid}: {q}")
            report_lines.append("")
            report_lines.append(f"- Ground truth: {label}")
            report_lines.append(f"- Variant A: predicted={ra.predicted}, score={ra.score:.2f}, veto={ra.veto_fired}")
            report_lines.append(f"- Variant B: predicted={rb.predicted}, score={rb.score:.2f}, veto={rb.veto_fired}")
            report_lines.append(f"- Variant A matched positive: {ra.matched_positive_phrases + ra.matched_chapter_verse}")
            report_lines.append(f"- Variant A matched context: {ra.matched_context_terms}")
            report_lines.append(f"- Variant A matched negative: {ra.matched_negative_phrases}")
            report_lines.append(f"- Variant B matched negative: {rb.matched_negative_phrases}")
            report_lines.append("")

    # Per-question traces.
    report_lines.append("## Per-Question Traces")
    report_lines.append("")
    report_lines.append(_format_trace(all_results_a, "A"))
    report_lines.append(_format_trace(all_results_b, "B"))

    report_lines.append("## Assumptions")
    report_lines.append("")
    report_lines.append(
        "- Positive phrase matching is case-insensitive substring matching."
    )
    report_lines.append(
        "- Chapter.verse patterns match both 'chapter X verse Y' and 'X.Y' formats."
    )
    report_lines.append(
        "- Context-dependent single terms (e.g., 'dharma', 'karma', 'Krishna') "
        "contribute +0.5 only when at least one explicit positive phrase has "
        "already matched in the same question."
    )
    report_lines.append(
        "- Strong unrelated-intent phrases contribute −1.5 each in both variants."
    )
    report_lines.append(
        "- Variant B veto fires when any strong unrelated-intent phrase matches, "
        "overriding the score-based decision."
    )
    report_lines.append(
        "- Threshold is fixed at score > 0 → in_scope for both variants; no tuning."
    )
    report_lines.append(
        "- Broad terms (temple, exercise, meditation, insomnia, yoga, chanting) "
        "are never vetoes in either variant. They contribute nothing on their "
        "own; 'meditation' also appears in the gated context-term list, so it "
        "contributes +0.5 only when a positive phrase has already matched."
    )
    report_lines.append("")
    report_lines.append("## End of Report")

    report = "\n".join(report_lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

    return report