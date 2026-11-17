"""Judges: functions that score an output against a case.

A judge returns a Judgment with a score in [0, 1] and its reasoning.
Deterministic judges are preferred wherever the task allows; an LLM judge
is a measurement instrument and must itself be measured — see calibration.py.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Protocol

from .cases import EvalCase


@dataclass(frozen=True)
class Judgment:
    score: float  # 0.0 .. 1.0
    reasoning: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0,1], got {self.score}")

    @property
    def passed(self) -> bool:
        return self.score >= 0.5


class Judge(Protocol):
    name: str

    def judge(self, case: EvalCase, output: str) -> Judgment: ...


class ExactMatch:
    """Output must equal the reference exactly (whitespace-trimmed)."""

    name = "exact_match"

    def judge(self, case: EvalCase, output: str) -> Judgment:
        ok = output.strip() == str(case.reference).strip()
        return Judgment(1.0 if ok else 0.0, "exact match" if ok else "mismatch")


class MustContain:
    """Reference is a list of required substrings (case-insensitive).
    Score is the fraction present — partial credit, visible in the reasoning."""

    name = "must_contain"

    def judge(self, case: EvalCase, output: str) -> Judgment:
        required = case.reference if isinstance(case.reference, list) else [case.reference]
        lowered = output.lower()
        missing = [r for r in required if str(r).lower() not in lowered]
        score = (len(required) - len(missing)) / len(required)
        reason = "all present" if not missing else f"missing: {missing}"
        return Judgment(score, reason)


class NumericTolerance:
    """Last number in the output must match the reference within tolerance.
    For agents whose answers end in a number the model must not improvise."""

    name = "numeric_tolerance"
    _NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")

    def __init__(self, rel_tol: float = 1e-4):
        self.rel_tol = rel_tol

    def judge(self, case: EvalCase, output: str) -> Judgment:
        matches = self._NUMBER.findall(output)
        if not matches:
            return Judgment(0.0, "no number found in output")
        got = float(matches[-1].replace(",", ""))
        want = float(case.reference)
        tol = abs(want) * self.rel_tol
        ok = abs(got - want) <= max(tol, 1e-9)
        return Judgment(
            1.0 if ok else 0.0,
            f"got {got}, expected {want} (±{self.rel_tol:.0e} rel)",
        )


_JUDGE_PROMPT = """You are grading an AI agent's answer. Be strict and literal.

[QUESTION]
{input}

[REFERENCE — what a correct answer must convey]
{reference}

[AGENT ANSWER]
{output}

Reply with ONLY a JSON object: {{"score": <0.0-1.0>, "reasoning": "<one sentence>"}}
Score 1.0 only if the answer is fully correct and faithful to the reference;
0.0 if wrong, fabricated, or unresponsive; intermediate for partial correctness."""


class LLMJudge:
    """LLM-as-judge over any completion function `(prompt) -> str`.

    Model-agnostic by design: pass a closure over the Anthropic SDK, OpenAI
    SDK, or a local model. Never trust this judge until you have calibrated
    it against human labels (calibration.py) on YOUR task distribution.
    """

    name = "llm_judge"

    def __init__(self, complete: Callable[[str], str]):
        self._complete = complete

    def judge(self, case: EvalCase, output: str) -> Judgment:
        raw = self._complete(
            _JUDGE_PROMPT.format(input=case.input, reference=case.reference, output=output)
        )
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            data = json.loads(raw[start:end])
            return Judgment(float(data["score"]), str(data.get("reasoning", "")))
        except (ValueError, KeyError, TypeError) as e:
            # A judge that fails to parse is a failed measurement, not a pass.
            return Judgment(0.0, f"judge response unparseable ({e}): {raw[:120]!r}")


def anthropic_judge(model: str = "claude-haiku-5-5") -> LLMJudge:
    """Convenience constructor using the Anthropic SDK (optional dependency)."""
    import anthropic  # noqa: PLC0415 — optional import by design

    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        msg = client.messages.create(
            model=model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text

    return LLMJudge(complete)
