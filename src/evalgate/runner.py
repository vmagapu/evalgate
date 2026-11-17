"""Run a suite: agent × cases × judge -> Report."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .cases import EvalCase
from .judges import Judge, Judgment


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    tags: tuple[str, ...]
    output: str
    score: float
    passed: bool
    reasoning: str
    latency_ms: int
    error: str | None = None


@dataclass(frozen=True)
class Report:
    judge_name: str
    results: tuple[CaseResult, ...]

    @property
    def mean_score(self) -> float:
        return sum(r.score for r in self.results) / len(self.results)

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.error)

    def by_tag(self) -> dict[str, float]:
        """Mean score per tag — regressions hide inside aggregates."""
        buckets: dict[str, list[float]] = {}
        for r in self.results:
            for tag in r.tags:
                buckets.setdefault(tag, []).append(r.score)
        return {tag: sum(v) / len(v) for tag, v in sorted(buckets.items())}

    def scores(self) -> dict[str, float]:
        return {r.case_id: r.score for r in self.results}

    def save(self, path: str | Path) -> None:
        payload = {
            "judge": self.judge_name,
            "mean_score": round(self.mean_score, 4),
            "pass_rate": round(self.pass_rate, 4),
            "by_tag": {k: round(v, 4) for k, v in self.by_tag().items()},
            "scores": self.scores(),
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    def summary(self) -> str:
        lines = [
            f"judge={self.judge_name}  cases={len(self.results)}  "
            f"mean={self.mean_score:.3f}  pass_rate={self.pass_rate:.1%}  errors={self.errors}"
        ]
        for tag, score in self.by_tag().items():
            lines.append(f"  [{tag}] {score:.3f}")
        return "\n".join(lines)


Agent = Callable[[EvalCase], str]


def run_suite(agent: Agent, cases: list[EvalCase], judge: Judge) -> Report:
    """Agent exceptions score 0 and are recorded — a crashing agent is a
    failing agent, not a skipped measurement."""
    results = []
    for case in cases:
        start = time.monotonic()
        error = None
        try:
            output = agent(case)
            judgment = judge.judge(case, output)
        except Exception as e:  # noqa: BLE001 — by design: record, don't halt the suite
            output, judgment, error = "", Judgment(0.0, f"agent error: {e}"), str(e)
        results.append(
            CaseResult(
                case_id=case.id,
                tags=case.tags,
                output=output,
                score=judgment.score,
                passed=judgment.passed and error is None,
                reasoning=judgment.reasoning,
                latency_ms=int((time.monotonic() - start) * 1000),
                error=error,
            )
        )
    return Report(judge_name=judge.name, results=tuple(results))
