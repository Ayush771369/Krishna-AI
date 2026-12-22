"""Evaluation runner for the semantic prototype-based scope classifier.

Compares both embedding models (all-MiniLM-L6-v2, bge-base-en-v1.5) across all
scoring strategies (max, top-k k=3, category-balanced) against the preserved
keyword baseline (Variants A and B) on the fixed 86-question diagnostic
benchmark.

Isolated diagnostic experiment — does not modify production code, the keyword
baseline, or any dataset file.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)
from scope_experiment.classifier import classify_question as keyword_classify  # noqa: E402
from scope_experiment.datasets import load_all_datasets  # noqa: E402
from scope_experiment.semantic_classifier import (  # noqa: E402
    DEFAULT_THRESHOLD,
    SemanticResult,
    classify_question as semantic_classify,
    load_embedding_model,
)

# Scaling factor to express cosine-similarity margin (typically small, e.g.
# in [-1, 1]) on a 0–100 readability scale for the report.
MARGIN_SCALE = 100.0

# Thresholds for the predefined sensitivity analysis (diagnostic only — none
# is selected as optimal from the benchmark).
SENSITIVITY_THRESHOLDS = [-0.2, -0.1, 0.0, 0.1, 0.2]

# Models compared, evaluated with the same prototype bank, scoring methods,
# and evaluation data.
MODELS = ["all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"]

# Scoring strategies compared.
STRATEGIES = ["max", "topk", "category_balanced"]

# Keyword baseline variants.
KEYWORD_VARIANTS = ["A", "B"]

# Ambiguous entries flagged in the benchmark.
AMBIGUOUS_IDS = {"sc12", "sc22", "sc25"}


def _clear_model_cache() -> None:
    """Clear the semantic embedding model cache to measure fresh load time."""
    import scope_experiment.semantic_classifier as sc

    sc._MODEL_CACHE.clear()


def _is_model_cached(model_name: str) -> bool:
    """Check if a sentence-transformers model is already in the HF cache.

    Inspects the HF hub cache directory directly so no download is ever
    attempted. Returns False if the model is not cached, so the runner can
    skip it instead of hanging on a large download in an offline sandbox.
    sentence-transformers model IDs may be stored with or without an org
    prefix (e.g. ``all-MiniLM-L6-v2`` lives under
    ``models--sentence-transformers--all-MiniLM-L6-v2``), so both forms are
    checked.
    """
    cache_root = Path(os.path.expanduser("~")) / ".cache" / "huggingface" / "hub"
    if not cache_root.is_dir():
        return False

    def _has_nonempty_snapshot(model_dir: Path) -> bool:
        if not model_dir.is_dir():
            return False
        return any(
            snapshot_dir.is_dir() and any(snapshot_dir.iterdir())
            for snapshot_dir in model_dir.iterdir()
        )

    # Direct form: models--<org>--<name> (or models--<name> when no org).
    if _has_nonempty_snapshot(cache_root / ("models--" + model_name.replace("/", "--"))):
        return True
    # sentence-transformers form: models--sentence-transformers--<name>.
    if "/" not in model_name:
        if _has_nonempty_snapshot(
            cache_root / ("models--sentence-transformers--" + model_name)
        ):
            return True
    return False


def _metrics(results: List[Any]) -> Dict[str, Any]:
    """Compute classification metrics from a list of result objects.

    Each result must expose: ground_truth, predicted, and the boolean
    properties is_true_positive / is_true_negative / is_false_positive /
    is_false_negative.
    """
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

    precision_out = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_out = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_out = (
        2 * precision_out * recall_out / (precision_out + recall_out)
        if (precision_out + recall_out) > 0
        else 0.0
    )
    macro_f1 = (f1 + f1_out) / 2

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


def _format_metrics(m: Dict[str, Any], title: str) -> List[str]:
    lines = [
        f"### {title}",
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
        "#### Confusion matrix",
        "",
        "| | Predicted in_scope | Predicted out_of_scope |",
        "|---|---|---|",
        f"| Actual in_scope | {m['confusion_matrix']['true_in_scope_predicted_in_scope']} | {m['confusion_matrix']['true_in_scope_predicted_out_of_scope']} |",
        f"| Actual out_of_scope | {m['confusion_matrix']['true_out_of_scope_predicted_in_scope']} | {m['confusion_matrix']['true_out_of_scope_predicted_out_of_scope']} |",
        "",
    ]
    return lines


def _run_keyword_baseline(
    items: List[Tuple[str, str, str]],
) -> Dict[str, List[Any]]:
    """Run keyword Variants A and B on all items (read-only, no modification)."""
    results: Dict[str, List[Any]] = {}
    for variant in KEYWORD_VARIANTS:
        results[f"keyword_variant_{variant}"] = [
            keyword_classify(q, label, variant=variant) for _, q, label in items
        ]
    return results


def _run_semantic_config(
    items: List[Tuple[str, str, str]],
    model_name: str,
    strategy: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[List[SemanticResult], float, float, str | None]:
    """Run one semantic model×strategy×threshold config.

    Returns (results, model_load_time_ms, avg_latency_ms, error_message).
    Clears the model cache first so load time reflects a cold start.
    If the model cannot be loaded, returns empty results with the error
    message so the runner can continue with other models.
    """
    _clear_model_cache()
    load_start = time.perf_counter()
    if not _is_model_cached(model_name):
        load_time_ms = (time.perf_counter() - load_start) * 1000.0
        return (
            [],
            load_time_ms,
            0.0,
            f"model {model_name} not cached offline — download skipped",
        )
    try:
        load_embedding_model(model_name)
    except Exception as exc:  # model load failure (OOM, corrupt cache, etc.)
        load_time_ms = (time.perf_counter() - load_start) * 1000.0
        return [], load_time_ms, 0.0, str(exc)
    load_time_ms = (time.perf_counter() - load_start) * 1000.0

    results: List[SemanticResult] = []
    for _, q, label in items:
        r = semantic_classify(
            q, label, model_name=model_name, strategy=strategy, threshold=threshold
        )
        results.append(r)

    avg_latency_ms = (
        sum(r.latency_ms for r in results) / len(results) if results else 0.0
    )
    return results, load_time_ms, avg_latency_ms, None


def _semantic_metrics(results: List[SemanticResult]) -> Dict[str, Any]:
    """Compute metrics from SemanticResult objects (predicted vs ground_truth)."""

    class _Wrapper:
        def __init__(self, r: SemanticResult):
            self.r = r

        @property
        def ground_truth(self) -> str:
            return self.r.ground_truth

        @property
        def predicted(self) -> str:
            return self.r.predicted

        @property
        def is_true_positive(self) -> bool:
            return self.r.ground_truth == "in_scope" and self.r.predicted == "in_scope"

        @property
        def is_true_negative(self) -> bool:
            return (
                self.r.ground_truth == "out_of_scope"
                and self.r.predicted == "out_of_scope"
            )

        @property
        def is_false_positive(self) -> bool:
            return (
                self.r.ground_truth == "out_of_scope"
                and self.r.predicted == "in_scope"
            )

        @property
        def is_false_negative(self) -> bool:
            return (
                self.r.ground_truth == "in_scope"
                and self.r.predicted == "out_of_scope"
            )

    wrapped = [_Wrapper(r) for r in results]
    return _metrics(wrapped)


def _dataset_subset(
    items: List[Tuple[str, str, str]],
    dataset_of: Dict[str, str],
    dataset_name: str,
) -> List[Tuple[str, str, str]]:
    return [item for item in items if dataset_of[item[0]] == dataset_name]


def _scope_subset(
    items: List[Tuple[str, str, str]],
    label: str,
) -> List[Tuple[str, str, str]]:
    return [item for item in items if item[2] == label]


def run_evaluation(
    backend_dir: str,
    output_path: str = None,
) -> str:
    """Run both embedding models across all strategies against the keyword
    baseline on all 86 questions and generate a markdown report.

    Returns the report as a string and writes it to output_path if given.
    """
    items, dataset_of = load_all_datasets(backend_dir)

    eval_items = _dataset_subset(items, dataset_of, "eval_questions")
    unans_items = _dataset_subset(items, dataset_of, "unanswerable_questions")
    cand_items = _dataset_subset(items, dataset_of, "scope_classification_candidates")
    cand_in = _scope_subset(cand_items, "in_scope")  # sc01–sc15
    cand_out = _scope_subset(cand_items, "out_of_scope")  # sc16–sc30

    report_lines: List[str] = []
    report_lines.append("# Semantic Scope Classifier — Evaluation Report")
    report_lines.append("")
    report_lines.append(
        "Isolated diagnostic experiment. No production code modified. The keyword "
        "baseline (Variants A and B) is preserved unchanged and included for "
        "comparison. No embeddings, NLI, or LLM classification is used in the "
        "keyword baseline; the semantic classifier uses sentence embeddings only."
    )
    report_lines.append("")
    report_lines.append(
        "The 86-question collection is a fixed diagnostic benchmark (examples have "
        "influenced prototype vocabulary design), not an independent held-out "
        "test set. No threshold is selected as optimal from this benchmark; the "
        "margin > 0.0 baseline and the predefined sensitivity table are reported "
        "for diagnostic insight only."
    )
    report_lines.append("")

    # ------------------------------------------------------------------
    # Keyword baseline results (preserved, read-only)
    # ------------------------------------------------------------------
    keyword_results = _run_keyword_baseline(items)
    keyword_agg = {
        variant: _metrics(keyword_results[f"keyword_variant_{variant}"])
        for variant in KEYWORD_VARIANTS
    }

    report_lines.append("## Keyword Baseline (preserved, for comparison)")
    report_lines.append("")
    for variant in KEYWORD_VARIANTS:
        m = keyword_agg[variant]
        report_lines.append(
            f"- Variant {variant}: P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} Acc={m['accuracy']:.3f} "
            f"TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}"
        )
    report_lines.append("")

    # ------------------------------------------------------------------
    # Semantic results: both models × all strategies × default threshold
    # ------------------------------------------------------------------
    semantic_results: Dict[str, List[SemanticResult]] = {}
    semantic_meta: Dict[str, Dict[str, float]] = {}
    semantic_errors: Dict[str, str] = {}  # config_key -> error message
    available_configs: List[str] = []  # configs whose model loaded successfully

    for model_name in MODELS:
        for strategy in STRATEGIES:
            config_key = f"{model_name}::{strategy}"
            res, load_ms, avg_latency_ms, err = _run_semantic_config(
                items, model_name, strategy, threshold=DEFAULT_THRESHOLD
            )
            if err:
                semantic_errors[config_key] = err
                continue
            semantic_results[config_key] = res
            semantic_meta[config_key] = {
                "load_time_ms": load_ms,
                "avg_latency_ms": avg_latency_ms,
            }
            available_configs.append(config_key)

    report_lines.append("## Aggregate Metrics")
    report_lines.append("")
    report_lines.append(
        "Semantic classifier results for both embedding models across all scoring "
        "strategies, at the default threshold (margin > 0.0). Keyword baseline is "
        "shown above for comparison."
    )
    report_lines.append("")
    if semantic_errors:
        report_lines.append("### Model load failures (skipped in metrics below)")
        report_lines.append("")
        for config_key, err in semantic_errors.items():
            report_lines.append(f"- {config_key}: {err[:200]}")
        report_lines.append("")
    for model_name in MODELS:
        for strategy in STRATEGIES:
            config_key = f"{model_name}::{strategy}"
            if config_key not in semantic_results:
                continue
            m = _semantic_metrics(semantic_results[config_key])
            meta = semantic_meta[config_key]
            report_lines.append(
                f"- {model_name} | {strategy}: P={m['precision']:.3f} "
                f"R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f} "
                f"TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']} "
                f"| load={meta['load_time_ms']:.0f}ms "
                f"avg_latency={meta['avg_latency_ms']:.1f}ms"
            )
    report_lines.append("")

    # ------------------------------------------------------------------
    # Per-dataset metrics
    # ------------------------------------------------------------------
    report_lines.append("## Per-Dataset Metrics")
    report_lines.append("")

    def dataset_block(title: str, subset: List[Tuple[str, str, str]]) -> List[str]:
        lines: List[str] = [f"### {title}", ""]
        # Keyword variants
        for variant in KEYWORD_VARIANTS:
            res = [
                keyword_classify(q, l, variant=variant) for _, q, l in subset
            ]
            m = _metrics(res)
            lines.append(
                f"Keyword Variant {variant}: P={m['precision']:.3f} "
                f"R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f} "
                f"TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}"
            )
        # Semantic (only configs whose model loaded successfully)
        for config_key in available_configs:
            model_name, strategy = config_key.split("::", 1)
            res = [
                semantic_classify(
                    q, l, model_name=model_name, strategy=strategy,
                    threshold=DEFAULT_THRESHOLD,
                )
                for _, q, l in subset
            ]
            m = _semantic_metrics(res)
            lines.append(
                f"Semantic {model_name} | {strategy}: P={m['precision']:.3f} "
                f"R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f} "
                f"TP={m['tp']} TN={m['tn']} FP={m['fp']} FN={m['fn']}"
            )
        lines.append("")
        return lines

    report_lines.extend(dataset_block(
        "eval_questions (41 clean in_scope)", eval_items
    ))
    report_lines.extend(dataset_block(
        "unanswerable_questions (15 clean out_of_scope)", unans_items
    ))
    report_lines.extend(dataset_block(
        "scope_candidates in_scope (sc01–sc15)", cand_in
    ))
    report_lines.extend(dataset_block(
        "scope_candidates out_of_scope (sc16–sc30)", cand_out
    ))

    # ------------------------------------------------------------------
    # Hard-positive recall / hard-negative specificity
    # ------------------------------------------------------------------
    report_lines.append("## Headline: Hard-Positive Recall and Hard-Negative Specificity")
    report_lines.append("")

    def headline_metrics(subset: List[Tuple[str, str, str]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for variant in KEYWORD_VARIANTS:
            res = [keyword_classify(q, l, variant=variant) for _, q, l in subset]
            out[f"keyword_variant_{variant}"] = _metrics(res)
        for config_key in available_configs:
            model_name, strategy = config_key.split("::", 1)
            res = [
                semantic_classify(
                    q, l, model_name=model_name, strategy=strategy,
                    threshold=DEFAULT_THRESHOLD,
                )
                for _, q, l in subset
            ]
            out[config_key] = _semantic_metrics(res)
        return out

    report_lines.append("### Hard-positive recall (sc01–sc15, ground truth = in_scope)")
    report_lines.append("")
    hp_metrics = headline_metrics(cand_in)
    for key, m in hp_metrics.items():
        recall = m["recall"]
        report_lines.append(
            f"- {key}: recall={recall:.3f} "
            f"(TP={m['tp']}/{m['tp'] + m['fn']})"
        )
    report_lines.append("")

    report_lines.append("### Hard-negative specificity (sc16–sc30, ground truth = out_of_scope)")
    report_lines.append("")
    hn_metrics = headline_metrics(cand_out)
    for key, m in hn_metrics.items():
        specificity = m["specificity"]
        report_lines.append(
            f"- {key}: specificity={specificity:.3f} "
            f"(TN={m['tn']}/{m['tn'] + m['fp']})"
        )
    report_lines.append("")

    # ------------------------------------------------------------------
    # Threshold sensitivity analysis (diagnostic only)
    # ------------------------------------------------------------------
    report_lines.append("## Threshold Sensitivity Analysis (diagnostic only — margin = in_scope − out_of_scope)")
    report_lines.append("")
    report_lines.append(
        "The margin > 0.0 threshold is an initial baseline, not statistically "
        "justified. The table below reports metrics at predefined thresholds "
        "for the all-MiniLM-L6-v2 × max configuration. No threshold is "
        "selected as optimal from the 86-question benchmark, and no "
        "optimized-threshold performance is presented as independent "
        "generalization."
    )
    report_lines.append("")
    report_lines.append(
        "| Threshold | Precision | Recall | F1 | Accuracy | Specificity | TP | TN | FP | FN |"
    )
    report_lines.append(
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    # Sensitivity on the first available config (MiniLM × max preferred).
    sens_config = next(
        (c for c in available_configs if c.startswith("all-MiniLM-L6-v2::max")),
        available_configs[0] if available_configs else None,
    )
    if sens_config:
        model_name, strategy = sens_config.split("::", 1)
        for thresh in SENSITIVITY_THRESHOLDS:
            res = [
                semantic_classify(
                    q, l, model_name=model_name, strategy=strategy,
                    threshold=thresh,
                )
                for _, q, l in items
            ]
            m = _semantic_metrics(res)
            report_lines.append(
                f"| {thresh:+.1f} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1']:.3f} | {m['accuracy']:.3f} | {m['specificity']:.3f} | "
                f"{m['tp']} | {m['tn']} | {m['fp']} | {m['fn']} |"
            )
    else:
        report_lines.append(
            "| — | — | — | — | — | — | — | — | — | — |"
        )
        report_lines.append(
            "| *No semantic model loaded — sensitivity analysis unavailable.* |"
        )
    report_lines.append("")

    # ------------------------------------------------------------------
    # Model comparison: load time, latency, memory
    # ------------------------------------------------------------------
    report_lines.append("## Model Comparison (load time, CPU inference latency)")
    report_lines.append("")
    report_lines.append(
        "| Model | Dimension | Approx. size | Load time | Avg latency/question | Status |"
    )
    report_lines.append(
        "|---|---|---|---|---|---|"
    )
    model_info = {
        "all-MiniLM-L6-v2": ("384", "~80 MB"),
        "BAAI/bge-base-en-v1.5": ("768", "~440 MB"),
    }
    for model_name in MODELS:
        dim, size = model_info[model_name]
        # Find any config for this model that loaded successfully
        model_configs = [c for c in available_configs if c.startswith(model_name + "::")]
        if model_configs:
            config_key = model_configs[0]
            meta = semantic_meta[config_key]
            load_ms = meta["load_time_ms"]
            latency_ms = meta["avg_latency_ms"]
            status = "loaded"
        elif model_name in [c.split("::")[0] for c in semantic_errors]:
            # Model failed to load
            err = semantic_errors[f"{model_name}::max"]
            load_ms = 0.0
            latency_ms = 0.0
            status = f"failed: {err[:100]}"
            report_lines.append(
                f"| {model_name} | {dim} | {size} | — | — | {status} |"
            )
            continue
        else:
            load_ms = 0.0
            latency_ms = 0.0
            status = "not attempted"
        report_lines.append(
            f"| {model_name} | {dim} | {size} | {load_ms:.0f}ms | {latency_ms:.1f}ms | {status} |"
        )
    report_lines.append("")
    report_lines.append(
        "Memory footprint is dominated by model weights (~80 MB for MiniLM, "
        "~440 MB for bge-base) plus negligible prototype embeddings. Both run "
        "on CPU in this sandbox."
    )
    report_lines.append("")

    # ------------------------------------------------------------------
    # Ambiguous entries (sc12, sc22, sc25)
    # ------------------------------------------------------------------
    report_lines.append("## Ambiguous Entries (sc12, sc22, sc25) — Individual Results")
    report_lines.append("")
    for qid, q, label in items:
        if qid in AMBIGUOUS_IDS:
            report_lines.append(f"### {qid}: {q}")
            report_lines.append("")
            report_lines.append(f"- Ground truth: {label}")
            for config_key in available_configs:
                model_name, strategy = config_key.split("::", 1)
                r = semantic_classify(
                    q, label, model_name=model_name, strategy=strategy,
                    threshold=DEFAULT_THRESHOLD,
                )
                report_lines.append(
                    f"- {model_name} | {strategy}: predicted={r.predicted}, "
                    f"margin={r.margin:.3f}, "
                    f"nearest_in=({r.nearest_prototype_in}), "
                    f"nearest_out=({r.nearest_prototype_out}), "
                    f"latency={r.latency_ms}ms"
                )
            report_lines.append("")

    # ------------------------------------------------------------------
    # Per-question traces
    # ------------------------------------------------------------------
    report_lines.append("## Per-Question Traces")
    report_lines.append("")
    # Use the first available config for traces (MiniLM × max preferred).
    trace_config = next(
        (c for c in available_configs if c.startswith("all-MiniLM-L6-v2::max")),
        available_configs[0] if available_configs else None,
    )
    if trace_config:
        model_name, strategy = trace_config.split("::", 1)
        report_lines.append(
            f"### Semantic — {model_name} | {strategy} | threshold = {DEFAULT_THRESHOLD}"
        )
        report_lines.append("")
        report_lines.append(
            "| Question | Ground truth | Predicted | Margin | Nearest in-scope prototype | Nearest out-of-scope prototype | Latency |"
        )
        report_lines.append(
            "|---|---|---|---|---|---|---|"
        )
        for qid, q, label in items:
            r = semantic_classify(
                q, label, model_name=model_name, strategy=strategy,
                threshold=DEFAULT_THRESHOLD,
            )
            q_short = q.replace("|", "\\|")
            report_lines.append(
                f"| {q_short} | {r.ground_truth} | {r.predicted} | {r.margin:.3f} | "
                f"{r.nearest_prototype_in} | {r.nearest_prototype_out} | {r.latency_ms}ms |"
            )
    else:
        report_lines.append(
            "*No semantic model loaded — per-question traces unavailable.*"
        )
    report_lines.append("")

    report_lines.append("## Assumptions")
    report_lines.append("")
    report_lines.append(
        "- Cosine similarity on L2-normalized sentence embeddings (range [-1, 1])."
    )
    report_lines.append(
        "- Prototype bank is fixed and hand-authored; no prototype is a paraphrase "
        "of any benchmark question (integrity audits run before evaluation)."
    )
    report_lines.append(
        "- Category-balanced scoring averages per-category max similarity with "
        "equal weight per category, correcting prototype-count bias (~28 in-scope "
        "vs ~16 out-of-scope prototypes)."
    )
    report_lines.append(
        "- Threshold margin > 0.0 is an initial baseline only; sensitivity table "
        "is diagnostic, not an optimized operating point."
    )
    report_lines.append(
        "- Keyword baseline (Variants A and B) is imported read-only and not "
        "modified."
    )
    report_lines.append("")
    report_lines.append("## End of Report")

    report = "\n".join(report_lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

    return report
