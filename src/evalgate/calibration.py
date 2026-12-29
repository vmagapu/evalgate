"""Calibrate a judge against human labels.

An LLM judge is a measurement instrument. Before its scores mean anything,
measure IT: run it over outputs a human has already labeled and check
agreement. The gate accepts an LLM judge only with a calibration for exactly
that model, prompt and pass mark, and only when it rarely passes bad answers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .cases import EvalCase
from .judges import Judge, JudgeId, identify
from .stats import rate_upper_bound

MAX_FALSE_PASS = 0.10  # the upper bound on the false-pass rate must not exceed this


def _strict_bool(value: object) -> bool:
    if not isinstance(value, bool):  # bool("false") is True, which would corrupt the labels
        raise ValueError(f"human_pass must be true or false, got {value!r}")
    return value


@dataclass(frozen=True)
class LabeledExample:
    """A (case, output) pair with a human verdict."""

    case: EvalCase
    output: str
    human_pass: bool

    @staticmethod
    def from_dict(d: dict) -> "LabeledExample":
        return LabeledExample(
            case=EvalCase.from_dict(d["case"]),
            output=d["output"],
            human_pass=_strict_bool(d["human_pass"]),
        )


def load_labeled(path: str | Path) -> list[LabeledExample]:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    return [LabeledExample.from_dict(json.loads(ln)) for ln in lines]


@dataclass(frozen=True)
class Calibration:
    judge: JudgeId
    true_passes: int
    true_fails: int
    false_passes: int   # judge passed what the human failed (the dangerous one)
    false_fails: int    # judge failed what the human passed
    disagreements: tuple[str, ...] = ()  # case ids to review by hand

    # Rates are always worked out from the counts, so a saved file cannot claim a rate it did not earn.

    @property
    def n(self) -> int:
        return self.true_passes + self.true_fails + self.false_passes + self.false_fails

    @property
    def agreement(self) -> float:
        return (self.true_passes + self.true_fails) / self.n

    @property
    def cohens_kappa(self) -> float:
        """Agreement beyond what the two pass rates would produce by chance."""
        judge_pass = (self.true_passes + self.false_passes) / self.n
        human_pass = (self.true_passes + self.false_fails) / self.n
        chance = judge_pass * human_pass + (1 - judge_pass) * (1 - human_pass)
        return 0.0 if chance == 1.0 else (self.agreement - chance) / (1 - chance)

    @property
    def human_fails(self) -> int:
        return self.true_fails + self.false_passes

    @property
    def false_pass_rate(self) -> float:
        return self.false_passes / self.human_fails if self.human_fails else 0.0

    @property
    def false_fail_rate(self) -> float:
        human_passes = self.true_passes + self.false_fails
        return self.false_fails / human_passes if human_passes else 0.0

    @property
    def false_pass_upper(self) -> float:
        """95% upper bound. With few failed examples this stays high, however good the judge looks."""
        return rate_upper_bound(self.false_passes, self.human_fails)

    def problems(self, judge: JudgeId) -> list[str]:
        """Why this calibration does not let `judge` gate. Empty means it does."""
        if judge.fingerprint != self.judge.fingerprint:
            return ["the calibration is for a different model, prompt or pass mark"]
        if self.false_pass_upper > MAX_FALSE_PASS:
            return [
                f"its false-pass rate could be as high as {self.false_pass_upper:.1%}, above the "
                f"{MAX_FALSE_PASS:.0%} limit ({self.false_passes} of {self.human_fails} answers "
                "that a person failed were passed)"
            ]
        return []

    def summary(self) -> str:
        return (
            f"n={self.n}  agreement={self.agreement:.1%}  kappa={self.cohens_kappa:.3f}  "
            f"false_pass={self.false_pass_rate:.1%} (at most {self.false_pass_upper:.1%})  "
            f"false_fail={self.false_fail_rate:.1%}"
        )

    def save(self, path: str | Path) -> None:
        payload = {"kind": "calibration", "format": 2, **asdict(self)}
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_calibration(path: str | Path) -> Calibration:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("kind") != "calibration":
        raise ValueError(f"{path} is not a calibration file")
    counts = {k: data[k] for k in ("true_passes", "true_fails", "false_passes", "false_fails")}
    if any(type(v) is not int or v < 0 for v in counts.values()) or not sum(counts.values()):
        raise ValueError(f"{path}: counts must be whole numbers, and not all zero")
    return Calibration(JudgeId(**data["judge"]), **counts, disagreements=tuple(data["disagreements"]))


def calibrate(judge: Judge, labeled: list[LabeledExample]) -> Calibration:
    """A judge that raises stops the calibration: a judge that fails to answer is not measured."""
    if not labeled:
        raise ValueError("no labeled examples")
    judge_id = identify(judge)
    counts = {(True, True): 0, (True, False): 0, (False, True): 0, (False, False): 0}
    disagreements: list[str] = []
    for ex in labeled:
        predicted = judge.judge(ex.case, ex.output).score >= judge_id.pass_mark
        counts[predicted, ex.human_pass] += 1
        if predicted != ex.human_pass:
            disagreements.append(ex.case.id)
    return Calibration(
        judge=judge_id,
        true_passes=counts[True, True],
        true_fails=counts[False, False],
        false_passes=counts[True, False],
        false_fails=counts[False, True],
        disagreements=tuple(disagreements),
    )
