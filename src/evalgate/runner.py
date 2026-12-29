"""Run a suite several times: agent × cases × runs -> Report.

A report keeps every output, so it can be judged again later without calling
the agent (`replay`), and the same file always gives the same verdict.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .cases import EvalCase
from .judges import Judge, JudgeError, JudgeId, identify

DEFAULT_RUNS = 5
FORMAT = 2

Agent = Callable[[EvalCase], str]


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class CaseResult:
    """One run of one case."""

    case_id: str
    run: int
    tags: tuple[str, ...]
    input_hash: str
    reference_hash: str
    output: str
    score: float | None  # None when the judge failed
    reasoning: str = ""
    latency_ms: int = 0
    error: str | None = None        # the agent failed: scores 0
    judge_error: str | None = None  # the judge failed: nothing was measured


@dataclass(frozen=True)
class Report:
    judge: JudgeId
    results: tuple[CaseResult, ...]

    def passed(self, r: CaseResult) -> bool:
        return r.error is None and r.score is not None and r.score >= self.judge.pass_mark

    def by_case(self) -> dict[str, list[CaseResult]]:
        out: dict[str, list[CaseResult]] = {}
        for r in self.results:
            out.setdefault(r.case_id, []).append(r)
        return out

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.error)

    @property
    def judge_errors(self) -> list[str]:
        return [f"{r.case_id} (run {r.run}): {r.judge_error}" for r in self.results if r.judge_error]

    def require_measured(self) -> None:
        if self.judge_errors:
            raise JudgeError(
                f"the judge failed on {len(self.judge_errors)} of {len(self.results)} answers, "
                f"so there is no verdict. First: {self.judge_errors[0]}"
            )

    @property
    def pass_rate(self) -> float:
        self.require_measured()
        return sum(map(self.passed, self.results)) / len(self.results)

    @property
    def mean_score(self) -> float:
        self.require_measured()
        return sum(r.score or 0.0 for r in self.results) / len(self.results)

    def by_tag(self) -> dict[str, float]:
        """Pass rate per tag — regressions hide inside aggregates."""
        self.require_measured()
        buckets: dict[str, list[bool]] = {}
        for r in self.results:
            for tag in r.tags:
                buckets.setdefault(tag, []).append(self.passed(r))
        return {tag: sum(v) / len(v) for tag, v in sorted(buckets.items())}

    def summary(self) -> str:
        cases = self.by_case()
        head = f"judge={self.judge.name}  cases={len(cases)}  answers={len(self.results)}  errors={self.errors}"
        if self.judge_errors:
            return f"{head}  judge_errors={len(self.judge_errors)}"
        lines = [f"{head}  pass_rate={self.pass_rate:.1%}  mean_score={self.mean_score:.3f}"]
        lines += [f"  [{tag}] {rate:.1%}" for tag, rate in self.by_tag().items()]
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        payload = {
            "kind": "run",
            "format": FORMAT,
            "judge": asdict(self.judge),
            "results": [asdict(r) for r in self.results],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_report(path: str | Path) -> Report:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "run" or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a saved run (format {FORMAT})")
    results = tuple(CaseResult(**{**r, "tags": tuple(r["tags"])}) for r in data["results"])
    if not results:
        raise ValueError(f"{path} holds no results")
    for r in results:
        if (r.score is None) != (r.judge_error is not None):
            raise ValueError(f"{path}: case '{r.case_id}' run {r.run} needs a score or a judge error, not both")
    return Report(JudgeId(**data["judge"]), results)


def _judge_answer(judge: Judge, case: EvalCase, run: int, output: str, error: str | None, ms: int) -> CaseResult:
    score, reasoning, judge_error = 0.0, f"agent error: {error}", None
    if error is None:
        try:
            judgment = judge.judge(case, output)
            score, reasoning = judgment.score, judgment.reasoning
        except Exception as e:  # noqa: BLE001 — keep the answer: it can be replayed once the judge works
            score, reasoning, judge_error = None, "", f"{type(e).__name__}: {e}"
    return CaseResult(
        case_id=case.id,
        run=run,
        tags=case.tags,
        input_hash=_hash(case.input),
        reference_hash=_hash(case.reference),
        output=output,
        score=score,
        reasoning=reasoning,
        latency_ms=ms,
        error=error,
        judge_error=judge_error,
    )


def _check_cases(cases: list[EvalCase]) -> None:
    if not cases:
        raise ValueError("no cases")
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("duplicate case ids")


def run_suite(agent: Agent, cases: list[EvalCase], judge: Judge, runs: int = DEFAULT_RUNS) -> Report:
    """Agent exceptions score 0 and are recorded — a crashing agent is a
    failing agent, not a skipped measurement. Judge exceptions are recorded
    separately, and the gate gives no verdict while there are any."""
    _check_cases(cases)
    if runs < 1:
        raise ValueError(f"runs must be at least 1, got {runs}")
    judge_id = identify(judge)
    results = []
    for run in range(1, runs + 1):
        for case in cases:
            start = time.monotonic()
            output, error = "", None
            try:
                output = agent(case)
                if not isinstance(output, str):
                    raise TypeError(f"agent returned {type(output).__name__}, expected str")
            except Exception as e:  # noqa: BLE001 — by design: record, don't halt the suite
                output, error = "", f"{type(e).__name__}: {e}"
            ms = int((time.monotonic() - start) * 1000)
            results.append(_judge_answer(judge, case, run, output, error, ms))
    return Report(judge_id, tuple(results))


def replay(saved: Report, cases: list[EvalCase], judge: Judge) -> Report:
    """Judge saved outputs again, without calling the agent."""
    _check_cases(cases)
    answers = saved.by_case()
    missing = sorted(c.id for c in cases if c.id not in answers)
    if missing:
        raise ValueError(f"no saved output for: {', '.join(missing)}. Run the agent again")
    stale = sorted(c.id for c in cases if any(r.input_hash != _hash(c.input) for r in answers[c.id]))
    if stale:
        raise ValueError(f"the input changed since these outputs were saved: {', '.join(stale)}. Run the agent again")
    judge_id = identify(judge)
    return Report(
        judge_id,
        tuple(
            _judge_answer(judge, case, r.run, r.output, r.error, r.latency_ms)
            for case in cases
            for r in answers[case.id]
        ),
    )
