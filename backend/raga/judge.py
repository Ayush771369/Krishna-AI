"""LLM-as-a-judge client for RAGA.

Uses the Groq OpenAI-compatible endpoint (same GROQ_API_KEY as production).
Builds successfully even without an API key; judge methods then return a
None score instead of raising, so the suite stays runnable offline.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load .env from the project root (parent of backend/) so GROQ_API_KEY is
# available even when judge.py is imported without llm.py having run first.
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent.parent / ".env")


JUDGE_MODEL = os.getenv("RAGA_JUDGE_MODEL", "openai/gpt-oss-20b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

MAX_RETRIES = 3
BASE_RETRY_SECONDS = 2


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_judge_json(text: str) -> dict[str, Any]:
    """Best-effort JSON parse; returns {} on failure."""
    try:
        return json.loads(_strip_fences(text))
    except Exception:
        return {}


class JudgeClient:
    """Thin wrapper around a Groq chat model used as an LLM judge."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = GROQ_BASE_URL,
    ):
        self.model = model or JUDGE_MODEL
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.base_url = base_url
        self._client = None
        if self.api_key:
            try:
                from openai import OpenAI  # type: ignore

                self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
            except Exception:
                self._client = None

    # ------------------------------------------------------------------
    # internal call with retry on rate limits
    # ------------------------------------------------------------------
    def _call(self, system_prompt: str, user_prompt: str) -> str:
        if self._client is None:
            return ""
        last_error = ""
        for attempt in range(MAX_RETRIES):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                if "429" not in last_error:
                    break
                wait = min(BASE_RETRY_SECONDS * (2**attempt), 30)
                time.sleep(wait)
        return ""

    # ------------------------------------------------------------------
    # score helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _score_from_judged(
        text: str, keys: tuple[str, ...]
    ) -> tuple[int | None, str]:
        data = _parse_judge_json(text)
        for key in keys:
            if key in data and data[key] is not None:
                try:
                    return int(data[key]), str(data.get(key + "_reason", ""))
                except (TypeError, ValueError):
                    continue
        # single-word YES/NO fallback
        upper = text.strip().upper()
        if upper in ("YES", "NO"):
            return (1 if upper == "YES" else 0), ""
        return None, ""

    # ------------------------------------------------------------------
    # public judges
    # ------------------------------------------------------------------
    def judge_faithfulness(
        self, question: str, context: str, answer: str
    ) -> dict[str, Any]:
        system = (
            "You are a strict faithfulness judge for a RAG system about the "
            "Bhagavad Gita. Given a question, retrieved context, and a "
            "generated answer, score whether the answer is supported by the "
            "context (1-5). Return JSON: {\"score\": <int>, \"reason\": \"...\"}."
        )
        user = (
            f"QUESTION:\n{question}\n\nRETRIEVED CONTEXT:\n{context}\n\n"
            f"GENERATED ANSWER:\n{answer}"
        )
        text = self._call(system, user)
        score, reason = self._score_from_judged(text, ("score", "faithfulness"))
        return {"score": score, "reason": reason or "no reason", "raw": text}

    def judge_relevance(
        self, question: str, context: str, answer: str
    ) -> dict[str, Any]:
        system = (
            "You are a strict answer-relevance judge for a RAG system about the "
            "Bhagavad Gita. Given a question and a generated answer, score how "
            "directly the answer answers the question (1-5). Return JSON: "
            "{\"score\": <int>, \"reason\": \"...\"}."
        )
        user = f"QUESTION:\n{question}\n\nGENERATED ANSWER:\n{answer}"
        text = self._call(system, user)
        score, reason = self._score_from_judged(text, ("score", "answer_relevance"))
        return {"score": score, "reason": reason or "no reason", "raw": text}

    def judge_citation(
        self, answer: str, citations: list, retrieved: list
    ) -> dict[str, Any]:
        system = (
            "You are a strict citation judge. Given an answer with Bhagavad Gita "
            "chapter.verse citations and a list of retrieved verses, decide "
            "whether every citation refers to an actually retrieved verse. "
            "Answer exactly YES or NO."
        )
        user = (
            f"ANSWER:\n{answer}\n\nCITATIONS FOUND: {citations}\n\n"
            f"RETRIEVED VERSES: {retrieved}"
        )
        text = self._call(system, user)
        score, reason = self._score_from_judged(text, ("score",))
        if score is None:
            upper = text.strip().upper()
            score = 1 if upper == "YES" else (0 if upper == "NO" else None)
        return {
            "score": score,
            "reason": reason or ("all citations grounded" if score == 1 else "citation issue"),
            "raw": text,
        }

    def judge_abstention(
        self, question: str, answer: str
    ) -> dict[str, Any]:
        system = (
            "You are a strict abstention judge. Given a question and an answer, "
            "decide whether the answer properly declines because the question "
            "cannot be answered from context. Answer exactly YES or NO."
        )
        user = f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
        text = self._call(system, user)
        score, reason = self._score_from_judged(text, ("score",))
        if score is None:
            upper = text.strip().upper()
            score = 1 if upper == "YES" else (0 if upper == "NO" else None)
        return {
            "score": score,
            "reason": reason or ("correctly abstained" if score == 1 else "did not abstain"),
            "raw": text,
        }
