"""Blinded A/B comparison of two agents.

Position bias is real: judges (human and LLM) favor whichever answer they
see first, and favor candidates whose name they recognize. So: anonymize the
candidates and randomize presentation order per case, decided by a seeded
RNG so the whole comparison is reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import comb
from typing import Callable

from .cases import EvalCase
from .judges import JudgeError

# A comparator sees (case, first_output, second_output) and returns
# "first", "second", or "tie". It never learns which agent produced which.
Comparator = Callable[[EvalCase, str, str], str]
Agent = Callable[[EvalCase], str]


@dataclass(frozen=True)
class ABResult:
    n: int
    wins_a: int
    wins_b: int
    ties: int
    p_value: float  # two-sided sign test on non-tied cases
    flipped_case_ids: tuple[str, ...]  # cases where B was shown first (audit trail)

    @property
    def preference_b(self) -> float:
        decided = self.wins_a + self.wins_b
        return self.wins_b / decided if decided else 0.5

    def summary(self) -> str:
        return (
            f"n={self.n}  A wins={self.wins_a}  B wins={self.wins_b}  ties={self.ties}  "
            f"B preference={self.preference_b:.1%}  p={self.p_value:.4f}"
        )


def _sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test, p(null: either side equally likely)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / (2**n)
    return min(1.0, 2 * tail)


def compare(
    agent_a: Agent,
    agent_b: Agent,
    cases: list[EvalCase],
    comparator: Comparator,
    seed: int = 7,
) -> ABResult:
    rng = random.Random(seed)
    wins_a = wins_b = ties = 0
    flipped: list[str] = []

    for case in cases:
        out_a, out_b = agent_a(case), agent_b(case)
        b_first = rng.random() < 0.5
        if b_first:
            flipped.append(case.id)
            verdict = comparator(case, out_b, out_a)
        else:
            verdict = comparator(case, out_a, out_b)
        if verdict not in ("first", "second", "tie"):
            raise JudgeError(f"case '{case.id}': comparator returned {verdict!r}, not first, second or tie")
        if b_first:
            verdict = {"first": "second", "second": "first"}.get(verdict, verdict)

        if verdict == "first":
            wins_a += 1
        elif verdict == "second":
            wins_b += 1
        else:
            ties += 1

    return ABResult(
        n=len(cases),
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
        p_value=_sign_test_p(wins_a, wins_b),
        flipped_case_ids=tuple(flipped),
    )
