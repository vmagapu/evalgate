"""Judges: functions that score an output against a case.

A judge returns a Judgment with a score in [0, 1] and its reasoning, and
declares the score that counts as a pass (`pass_mark`). A judge that cannot
do its job raises: that is a failed measurement, not a failed agent.
Deterministic judges are preferred wherever the task allows; an LLM judge
is a measurement instrument and must itself be measured — see calibration.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .cases import EvalCase


class JudgeError(Exception):
    """The judge did not produce a usable judgment."""


@dataclass(frozen=True)
class Judgment:
    score: float  # 0.0 .. 1.0
    reasoning: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0,1], got {self.score}")


class Judge(Protocol):
    """`name`, `pass_mark` and `judge` are required.

    Set `deterministic = True` if the judge is plain code. Any other judge must
    be calibrated before it can gate. A judge with settings of its own should
    also define `settings()`, so that changing them counts as a new judge.
    """

    name: str
    pass_mark: float

    def judge(self, case: EvalCase, output: str) -> Judgment: ...


@dataclass(frozen=True)
class JudgeId:
    """Which instrument took the measurement. Scores from two different ones are not comparable."""

    name: str
    pass_mark: float
    deterministic: bool
    fingerprint: str


def identify(judge: Judge) -> JudgeId:
    mark = float(judge.pass_mark)
    if not 0.0 < mark <= 1.0:
        raise ValueError(f"pass_mark must be above 0 and at most 1, got {mark}")
    settings: dict[str, Any] = getattr(judge, "settings", dict)()
    payload = json.dumps([judge.name, mark, settings], sort_keys=True)
    return JudgeId(
        name=judge.name,
        pass_mark=mark,
        deterministic=getattr(judge, "deterministic", False) is True,
        fingerprint=hashlib.sha256(payload.encode()).hexdigest()[:16],
    )


def _reference(case: EvalCase) -> Any:
    if case.reference is None or case.reference == [] or case.reference == "":
        raise JudgeError(f"case '{case.id}' has no reference to judge against")
    return case.reference


class ExactMatch:
    """Output must equal the reference exactly (whitespace-trimmed)."""

    name = "exact_match"
    deterministic = True
    pass_mark = 1.0

    def judge(self, case: EvalCase, output: str) -> Judgment:
        ok = output.strip() == str(_reference(case)).strip()
        return Judgment(1.0 if ok else 0.0, "exact match" if ok else "mismatch")


class MustContain:
    """Reference is a list of required substrings (case-insensitive).
    Score is the fraction present, but by default only all of them is a pass:
    an answer that leaves out a required fact is wrong."""

    name = "must_contain"
    deterministic = True

    def __init__(self, pass_mark: float = 1.0):
        self.pass_mark = pass_mark

    def judge(self, case: EvalCase, output: str) -> Judgment:
        reference = _reference(case)
        required = reference if isinstance(reference, list) else [reference]
        lowered = output.lower()
        missing = [r for r in required if str(r).lower() not in lowered]
        score = (len(required) - len(missing)) / len(required)
        reason = "all present" if not missing else f"missing: {missing}"
        return Judgment(score, reason)


class NumericTolerance:
    """Last number in the output must match the reference within tolerance.
    For agents whose answers end in a number the model must not improvise."""

    name = "numeric_tolerance"
    deterministic = True
    pass_mark = 1.0
    _NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")

    def __init__(self, rel_tol: float = 1e-4):
        self.rel_tol = rel_tol

    def settings(self) -> dict[str, Any]:
        return {"rel_tol": self.rel_tol}

    def judge(self, case: EvalCase, output: str) -> Judgment:
        want = float(_reference(case))
        matches = self._NUMBER.findall(output)
        if not matches:
            return Judgment(0.0, "no number found in output")
        got = float(matches[-1].replace(",", ""))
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
    SDK, or a local model, and name the model so that a change of model is
    noticed. The gate refuses this judge until it has been calibrated against
    human labels (calibration.py) with the same model, prompt and pass mark.
    """

    name = "llm_judge"
    deterministic = False

    def __init__(
        self,
        complete: Callable[[str], str],
        *,
        model: str,
        pass_mark: float = 0.5,
        prompt: str = _JUDGE_PROMPT,
    ):
        self._complete = complete
        self.model = model
        self.pass_mark = pass_mark
        self.prompt = prompt

    def settings(self) -> dict[str, Any]:
        return {"model": self.model, "prompt": self.prompt}

    def judge(self, case: EvalCase, output: str) -> Judgment:
        raw = self._complete(
            self.prompt.format(input=case.input, reference=case.reference, output=output)
        )
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            data = json.loads(raw[start:end])
            return Judgment(float(data["score"]), str(data.get("reasoning", "")))
        except (ValueError, KeyError, TypeError) as e:
            raise JudgeError(f"unusable judge response ({e}): {raw[:120]!r}") from e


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

    return LLMJudge(complete, model=model)
