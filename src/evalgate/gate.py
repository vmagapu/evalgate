"""The regression gate: ship/no-ship for non-deterministic software.

Compare a run against a committed baseline. The gate fails loudly when
quality drops beyond tolerance — overall, per tag, or on any case that
regresses from pass to fail. Designed for CI: `GateResult.passed` maps to
the process exit code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .runner import Report


@dataclass(frozen=True)
class GateConfig:
    max_mean_drop: float = 0.02      # overall mean score may drop at most this much
    max_tag_drop: float = 0.05       # any single tag may drop at most this much
    forbid_case_regressions: bool = True  # no case may go pass -> fail
    min_pass_rate: float = 0.0       # absolute floor, independent of baseline


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...] = field(default_factory=tuple)

    def summary(self) -> str:
        if self.passed:
            return "GATE PASS"
        return "GATE FAIL\n" + "\n".join(f"  - {f}" for f in self.failures)


def load_baseline(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def check(report: Report, baseline: dict, config: GateConfig = GateConfig()) -> GateResult:
    failures: list[str] = []

    mean_drop = baseline["mean_score"] - report.mean_score
    if mean_drop > config.max_mean_drop:
        failures.append(
            f"mean score dropped {mean_drop:.3f} "
            f"({baseline['mean_score']:.3f} -> {report.mean_score:.3f}), "
            f"allowed {config.max_mean_drop:.3f}"
        )

    current_tags = report.by_tag()
    for tag, base_score in baseline.get("by_tag", {}).items():
        if tag in current_tags:
            drop = base_score - current_tags[tag]
            if drop > config.max_tag_drop:
                failures.append(
                    f"tag '{tag}' dropped {drop:.3f} "
                    f"({base_score:.3f} -> {current_tags[tag]:.3f})"
                )

    if config.forbid_case_regressions:
        current_scores = report.scores()
        regressed = [
            case_id
            for case_id, base_score in baseline.get("scores", {}).items()
            if base_score >= 0.5 and current_scores.get(case_id, 0.0) < 0.5
        ]
        if regressed:
            failures.append(f"cases regressed pass->fail: {sorted(regressed)}")

    if report.pass_rate < config.min_pass_rate:
        failures.append(
            f"pass rate {report.pass_rate:.1%} below floor {config.min_pass_rate:.1%}"
        )

    return GateResult(passed=not failures, failures=tuple(failures))
