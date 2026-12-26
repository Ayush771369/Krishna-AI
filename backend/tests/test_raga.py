"""RAGA test suite — retrieval metrics, LLM judge, generation assessment,
end-to-end runner, and report writers."""

from __future__ import annotations

import math
import os


def test_recall_at_k():
    from raga.metrics import recall_at_k

    assert recall_at_k([(1, 1), (2, 2), (3, 3)], (2, 2), 3) == 1.0
    assert recall_at_k([(1, 1), (2, 2), (3, 3)], (9, 9), 3) == 0.0
    assert recall_at_k([(1, 1), (2, 2), (3, 3)], (1, 1), 1) == 1.0
    assert recall_at_k([(1, 1), (2, 2), (3, 3)], (1, 1), 2) == 1.0


def test_mrr_at_k():
    from raga.metrics import mrr_at_k

    assert mrr_at_k([(1, 1), (2, 2), (3, 3)], (2, 2), 3) == 1.0 / 2
    assert mrr_at_k([(1, 1), (2, 2), (3, 3)], (9, 9), 3) == 0.0
    assert mrr_at_k([(1, 1), (2, 2), (3, 3)], (1, 1), 3) == 1.0


def test_ndcg_at_k():
    from raga.metrics import ndcg_at_k

    assert ndcg_at_k([(1, 1), (2, 2), (3, 3)], (1, 1), 3) == 1.0
    assert ndcg_at_k([(1, 1), (2, 2), (3, 3)], (3, 3), 3) == 1.0 / math.log2(4)
    assert ndcg_at_k([(1, 1), (2, 2), (3, 3)], (9, 9), 3) == 0.0


def test_judge_client_builds_without_key_returns_none():
    from raga.judge import JudgeClient

    old = os.environ.pop("GROQ_API_KEY", None)
    try:
        client = JudgeClient()
        assert client is not None
        res = client.judge_faithfulness("q", "c", "a")
        assert res["score"] is None
    finally:
        if old is not None:
            os.environ["GROQ_API_KEY"] = old


def test_evaluate_generation_structure():
    from raga.generation import evaluate_generation

    class FakeJudge:
        def judge_faithfulness(self, q, c, a):
            return {"score": 5, "reason": "ok", "raw": "{}"}

        def judge_relevance(self, q, c, a):
            return {"score": 4, "reason": "ok", "raw": "{}"}

        def judge_citation(self, a, cits, ret):
            return {"score": 5, "reason": "ok", "raw": "{}"}

        def judge_abstention(self, q, a):
            return {"score": 1, "reason": "ok", "raw": "{}"}

    questions = [{"id": "q1", "question": "Q?", "gold": [[2, 47]]}]
    result = evaluate_generation(FakeJudge(), questions, limit=1)
    assert result["n_questions"] == 1
    assert result["faithfulness_rate"] == 1.0
    assert result["per_question"][0]["id"] == "q1"


def test_run_raga_returns_combined_result():
    from raga.runner import run_raga

    class FakeJudge:
        def judge_faithfulness(self, q, c, a):
            return {"score": 5, "reason": "ok", "raw": "{}"}

        def judge_relevance(self, q, c, a):
            return {"score": 4, "reason": "ok", "raw": "{}"}

        def judge_citation(self, a, cits, ret):
            return {"score": 5, "reason": "ok", "raw": "{}"}

        def judge_abstention(self, q, a):
            return {"score": 1, "reason": "ok", "raw": "{}"}

    result = run_raga(retrieve_fn=None, limit=1, judge=lambda: FakeJudge())
    assert "retrieval" in result
    assert "generation" in result
    assert "system" in result


def test_write_reports_creates_files(tmp_path):
    from raga.report import write_json_report, write_markdown_report

    result = {"retrieval": {}, "generation": {}, "system": {}}
    write_json_report(result, tmp_path / "out.json")
    write_markdown_report(result, tmp_path / "out.md")
    assert (tmp_path / "out.json").exists()
    assert (tmp_path / "out.md").exists()


def test_raga_smoke_run_skips_without_key(monkeypatch):
    """End-to-end smoke run without a judge API key: completes offline."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from raga.runner import run_raga

    result = run_raga(limit=1, judge=True)
    assert set(result) == {"retrieval", "generation", "system"}
    assert result["system"]["n_queries"] == 1
    assert result["generation"]["n_questions"] == 1
