"""RAGA report writers.

Emits JSON and Markdown reports of a :func:`raga.runner.run_raga` result.
Reports land in ``backend/raga_reports/`` by default; an explicit output path
overrides the default location.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPORTS_DIR = Path(__file__).resolve().parent.parent / "raga_reports"


def _default_path(suffix: str) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return REPORTS_DIR / f"raga_report_{stamp}{suffix}"


def write_json_report(result: dict[str, Any], path: str | Path | None = None) -> Path:
    """Write a RAGA result as JSON. Returns the path written."""
    out = Path(path) if path is not None else _default_path(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, indent=2, default=str, ensure_ascii=False), encoding="utf-8"
    )
    return out


def write_markdown_report(result: dict[str, Any], path: str | Path | None = None) -> Path:
    """Write a RAGA result as Markdown. Returns the path written."""
    out = Path(path) if path is not None else _default_path(".md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_render_markdown(result), encoding="utf-8")
    return out


def _render_markdown(result: dict[str, Any]) -> str:
    retrieval = result.get("retrieval", {}) or {}
    generation = result.get("generation", {}) or {}
    system = result.get("system", {}) or {}

    lines = [
        "# RAGA Assessment Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## System",
        "",
        f"- Failure rate: {system.get('failure_rate', 0.0)}",
        f"- Failures: {system.get('failures', 0)}",
        f"- Queries: {system.get('n_queries', 0)}",
        f"- Retrieval p50/p95: {system.get('retrieval_p50_ms', 0.0)} / "
        f"{system.get('retrieval_p95_ms', 0.0)} ms",
        f"- Generation p50/p95: {system.get('generation_p50_ms', 0.0)} / "
        f"{system.get('generation_p95_ms', 0.0)} ms",
        "",
        "## Retrieval",
        "",
    ]
    for key in ("recall_at_k", "mrr_at_k", "ndcg_at_k"):
        if key in retrieval:
            lines.append(f"- {key}: {retrieval[key]}")
    lines += [
        "",
        "## Generation",
        "",
    ]
    for key in (
        "faithfulness_rate",
        "relevance_rate",
        "citation_grounding_rate",
        "n_questions",
    ):
        if key in generation:
            lines.append(f"- {key}: {generation[key]}")
    lines += ["", "## Per-question", ""]
    for pq in (retrieval.get("per_question") or [])[:5]:
        lines.append(f"- {pq}")
    return "\n".join(lines) + "\n"
