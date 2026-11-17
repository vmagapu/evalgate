"""Calibrate a judge against human labels.

An LLM judge is a measurement instrument. Before its scores mean anything,
measure IT: run it over outputs a human has already labeled and check
agreement. Ship the judge only when agreement clears your bar; re-calibrate
whenever the judge model or prompt changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .cases import EvalCase
from .judges import Judge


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
            human_pass=bool(d["human_pass"]),
        )


def load_labeled(path: str | Path) -> list[LabeledExample]:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    return [LabeledExample.from_dict(json.loads(ln)) for ln in lines]


@dataclass(frozen=True)
class Calibration:
    n: int
    agreement: float          # raw agreement rate
    cohens_kappa: float       # agreement corrected for chance
    false_pass_rate: float    # judge passed what the human failed (the dangerous one)
    false_fail_rate: float    # judge failed what the human passed
    disagreements: tuple[str, ...]  # case ids to review by hand

    def summary(self) -> str:
        return (
            f"n={self.n}  agreement={self.agreement:.1%}  kappa={self.cohens_kappa:.3f}  "
            f"false_pass={self.false_pass_rate:.1%}  false_fail={self.false_fail_rate:.1%}"
        )


def calibrate(judge: Judge, labeled: list[LabeledExample]) -> Calibration:
    if not labeled:
        raise ValueError("no labeled examples")

    tp = tn = fp = fn = 0
    disagreements: list[str] = []
    for ex in labeled:
        predicted = judge.judge(ex.case, ex.output).passed
        if predicted and ex.human_pass:
            tp += 1
        elif not predicted and not ex.human_pass:
            tn += 1
        elif predicted and not ex.human_pass:
            fp += 1
            disagreements.append(ex.case.id)
        else:
            fn += 1
            disagreements.append(ex.case.id)

    n = len(labeled)
    agreement = (tp + tn) / n

    # Cohen's kappa: agreement beyond what marginal label rates predict by chance.
    judge_pass = (tp + fp) / n
    human_pass = (tp + fn) / n
    chance = judge_pass * human_pass + (1 - judge_pass) * (1 - human_pass)
    kappa = 0.0 if chance == 1.0 else (agreement - chance) / (1 - chance)

    human_fails = fp + tn
    human_passes = tp + fn
    return Calibration(
        n=n,
        agreement=agreement,
        cohens_kappa=kappa,
        false_pass_rate=fp / human_fails if human_fails else 0.0,
        false_fail_rate=fn / human_passes if human_passes else 0.0,
        disagreements=tuple(disagreements),
    )
