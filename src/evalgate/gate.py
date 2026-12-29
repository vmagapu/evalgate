"""The gate: pass, fail, or cannot tell.

Compare a run with a committed baseline. Agents answer differently each time,
so the gate compares pass rates over several runs and asks whether the
difference is bigger than luck would explain:

    fail         the evidence shows the agent is worse than the tolerance allows
    pass         the evidence shows it is not
    cannot tell  the results are too noisy to say, and it says what would settle it
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path

from .calibration import Calibration
from .judges import JudgeId
from .runner import FORMAT, Report
from .stats import Interval, mean_interval, t_critical

PASS, FAIL, CANNOT_TELL = "pass", "fail", "cannot tell"
CRITICAL = "critical"  # a case with this tag must pass every run
MIN_CASES = 10         # below this, a lucky streak looks like certainty
_ROUNDING = 1e-9


class GateError(Exception):
    """The comparison could not be made at all."""


@dataclass(frozen=True)
class GateConfig:
    tolerance: float = 0.05       # how far the overall pass rate may drop
    tag_tolerance: float = 0.05   # how far the pass rate of one tag may drop
    min_pass_rate: float = 0.0    # absolute floor, independent of the baseline

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")


@dataclass(frozen=True)
class BaselineCase:
    scores: tuple[float, ...]
    tags: tuple[str, ...] = ()
    input_hash: str | None = None      # None in baselines recorded by v0.1
    reference_hash: str | None = None


@dataclass(frozen=True)
class Baseline:
    judge_name: str
    judge: JudgeId | None  # None in baselines recorded by v0.1
    cases: dict[str, BaselineCase]


@dataclass(frozen=True)
class GateResult:
    outcome: str
    overall: Interval | None
    failures: tuple[str, ...] = ()
    unclear: tuple[str, ...] = ()  # why the gate cannot tell
    notes: tuple[str, ...] = ()    # worth knowing, but never blocks

    @property
    def passed(self) -> bool:
        return self.outcome == PASS

    @property
    def exit_code(self) -> int:
        return {PASS: 0, FAIL: 1, CANNOT_TELL: 3}[self.outcome]

    def summary(self) -> str:
        lines = [f"GATE {self.outcome.upper()}"]
        if self.overall:
            lines.append(f"  change in pass rate: {self.overall}")
        lines += [f"  - {f}" for f in self.failures + self.unclear]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def record(report: Report, path: str | Path) -> None:
    """Accept this run as the baseline. Commit the file and review its diff like code."""
    report.require_measured()
    payload = {
        "kind": "baseline",
        "format": FORMAT,
        "judge": asdict(report.judge),
        "pass_rate": round(report.pass_rate, 4),
        "cases": {
            case_id: {
                "scores": [r.score for r in rs],
                "tags": list(rs[0].tags),
                "input_hash": rs[0].input_hash,
                "reference_hash": rs[0].reference_hash,
            }
            for case_id, rs in sorted(report.by_case().items())
        },
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_baseline(path: str | Path) -> Baseline:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a baseline")
    if "kind" not in data and "scores" in data:  # recorded by v0.1: one run per case
        cases = {k: BaselineCase((float(v),)) for k, v in data["scores"].items()}
        baseline = Baseline(data["judge"], None, cases)
    elif data.get("kind") == "baseline" and data.get("format") == FORMAT:
        judge = JudgeId(**data["judge"])
        cases = {
            k: BaselineCase(tuple(map(float, c["scores"])), tuple(c["tags"]), c["input_hash"], c["reference_hash"])
            for k, c in data["cases"].items()
        }
        baseline = Baseline(judge.name, judge, cases)
    else:
        raise ValueError(f"{path} is not a baseline this version can read")
    if not cases or any(not c.scores for c in cases.values()):
        raise ValueError(f"{path}: every baseline needs cases, and every case needs a score")
    return baseline


@dataclass(frozen=True)
class _Change:
    """How one case moved between the baseline and now."""

    before: float
    after: float
    runs_before: int
    runs_after: int

    @property
    def delta(self) -> float:
        return self.after - self.before


def _advice(changes: list[_Change], interval: Interval, tolerance: float) -> str:
    """Estimate what would settle an unclear result, assuming the change seen so far is real."""
    room = abs(interval.mean + tolerance)
    n = len(changes)

    def settled(cases: int, variance: float) -> bool:
        return t_critical(cases - 1) * sqrt(variance / cases) <= room

    options = []
    variance = interval.sd**2
    if n < MIN_CASES or variance > 0:
        cases = max(n + 1, MIN_CASES)
        while cases < 100_000 and not settled(cases, variance):
            cases = int(cases * 1.05) + 1
        if cases <= 20 * max(n, MIN_CASES):
            options.append(f"about {cases} cases")
    if n >= MIN_CASES and all(c.runs_before > 1 and c.runs_after > 1 for c in changes):
        # Split the spread into luck between runs, which more runs reduce, and real
        # differences between cases, which they do not.
        def luck(rate: float, runs: int) -> float:
            return rate * (1 - rate) * runs / (runs - 1)

        before = [luck(c.before, c.runs_before) for c in changes]
        after = [luck(c.after, c.runs_after) for c in changes]
        now = sum(b / c.runs_before + a / c.runs_after for b, a, c in zip(before, after, changes)) / n
        per_run = sum(before + after) / n
        real = max(variance - now, 0.0)
        most = max(max(c.runs_before, c.runs_after) for c in changes)
        runs = next((r for r in range(most + 1, 20 * most + 1) if settled(n, real + per_run / r)), None)
        if runs:
            options.append(f"about {runs} runs per case, in the baseline too")
    if options:
        return "To settle it, use " + " or ".join(options) + "."
    return "The change is so close to the tolerance that more data is unlikely to settle it. Decide by hand."


def check(
    report: Report,
    baseline: Baseline,
    config: GateConfig = GateConfig(),
    calibration: Calibration | None = None,
) -> GateResult:
    report.require_measured()
    judge = report.judge
    if not judge.deterministic:
        problems = calibration.problems(judge) if calibration else ["it has no calibration"]
        if problems:
            raise GateError(
                f"judge '{judge.name}' cannot gate yet: {problems[0]}. Run `evalgate calibrate`, "
                "or set `deterministic = True` on the judge if it is plain code"
            )
    same = baseline.judge.fingerprint == judge.fingerprint if baseline.judge else baseline.judge_name == judge.name
    if not same:
        raise GateError(
            "the baseline was scored by a different judge, or by the same one with other settings. "
            "Replay the baseline's run with this judge and record it again"
        )

    current = report.by_case()
    failures: list[str] = []
    unclear: list[str] = []
    notes: list[str] = []
    if baseline.judge is None:
        notes.append("this baseline is from v0.1, so changes to a case cannot be detected. Record it again")

    # The suite itself must be the same.
    removed = sorted(set(baseline.cases) - set(current))
    if removed:
        failures.append(f"cases removed since the baseline: {', '.join(removed)}. Record it again if intended")
    changed = sorted(
        k
        for k, b in baseline.cases.items()
        if k in current
        and b.input_hash is not None
        and (b.input_hash, b.reference_hash) != (current[k][0].input_hash, current[k][0].reference_hash)
    )
    if changed:
        failures.append(f"input or reference changed since the baseline: {', '.join(changed)}. Record it again if intended")
    added = sorted(set(current) - set(baseline.cases))
    if added:
        notes.append(f"not in the baseline, so not compared: {', '.join(added)}")

    # Tags count from both sides, so removing a tag does not remove a check.
    tags = {k: set(rs[0].tags) | set(baseline.cases[k].tags if k in baseline.cases else ()) for k, rs in current.items()}
    changes: dict[str, _Change] = {}
    broken: list[str] = []
    for case_id, rs in current.items():
        now = [report.passed(r) for r in rs]
        if CRITICAL in tags[case_id] and not all(now):
            failures.append(f"critical case '{case_id}' failed {now.count(False)} of {len(now)} runs")
        if case_id not in baseline.cases or case_id in changed:
            continue
        before = [s >= judge.pass_mark for s in baseline.cases[case_id].scores]
        changes[case_id] = _Change(sum(before) / len(before), sum(now) / len(now), len(before), len(now))
        if all(before) and not any(now):
            broken.append(case_id)
    if broken:
        failures.append(f"passed every baseline run and now fail every run: {', '.join(sorted(broken))}")

    # Overall.
    overall = None
    if changes:
        overall = mean_interval([c.delta for c in changes.values()])
        if len(changes) < MIN_CASES:
            unclear.append(
                f"{len(changes)} cases are too few to tell a change from luck. "
                + _advice(list(changes.values()), overall, config.tolerance)
            )
        elif overall.high < -config.tolerance - _ROUNDING:
            failures.append(f"the pass rate dropped by more than the {config.tolerance:.0%} tolerance")
        elif overall.low < -config.tolerance - _ROUNDING:
            unclear.append(
                f"the drop could be more or less than the {config.tolerance:.0%} tolerance. "
                + _advice(list(changes.values()), overall, config.tolerance)
            )
    else:
        unclear.append("no case can be compared with the baseline")

    # Per tag: a proven drop blocks, and an unclear one is only reported.
    for tag in sorted(set().union(*tags.values())):
        moved = [c.delta for k, c in changes.items() if tag in tags[k]]
        if len(moved) < MIN_CASES:
            continue
        interval = mean_interval(moved)
        if interval.high < -config.tag_tolerance - _ROUNDING:
            failures.append(f"tag '{tag}' dropped: {interval}")
        elif interval.low < -config.tag_tolerance - _ROUNDING:
            notes.append(f"tag '{tag}' is unclear: {interval}")

    if report.pass_rate < config.min_pass_rate:
        failures.append(f"pass rate {report.pass_rate:.1%} is below the floor of {config.min_pass_rate:.1%}")

    outcome = FAIL if failures else CANNOT_TELL if unclear else PASS
    return GateResult(outcome, overall, tuple(failures), tuple(unclear), tuple(notes))
