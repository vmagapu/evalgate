"""The statistics behind a verdict. Exact where possible, and standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import atan, cos, exp, inf, lgamma, log, log1p, pi, sin, sqrt
from typing import Callable, Sequence


@dataclass(frozen=True)
class Interval:
    """A mean, and the range the true value probably lies in."""

    n: int
    mean: float
    sd: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:+.1%} (95% interval {self.low:+.1%} to {self.high:+.1%}, {self.n} cases)"


def _bisect(f: Callable[[float], float], low: float, high: float) -> float:
    """Find where the increasing function f crosses zero."""
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if f(mid) < 0 else (low, mid)
    return (low + high) / 2


def _t_inside(t: float, df: int) -> float:
    """P(|T| <= t) for whole degrees of freedom (Abramowitz and Stegun 26.7.3 and 26.7.4)."""
    theta = atan(t / sqrt(df))
    c2 = cos(theta) ** 2
    odd = df % 2 == 1
    term = cos(theta) if odd else 1.0
    total = 0.0
    for k in range(3 if odd else 2, df + 1, 2):
        total += term
        term *= c2 * (k - 1) / k
    if odd:
        return (2 / pi) * (theta + sin(theta) * total)
    return sin(theta) * total


@lru_cache(maxsize=None)
def t_critical(df: int, confidence: float = 0.95) -> float:
    if df < 1:
        return inf
    if df > 2000:
        df = 2000  # already equal to the normal value to three decimals
    return _bisect(lambda t: _t_inside(t, df) - confidence, 0.0, 1000.0)


def mean_interval(values: Sequence[float]) -> Interval:
    """95% t interval for a mean. Give it one value per case: runs of the same
    case are not independent, so pooling them would make the range too narrow."""
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    mean = sum(values) / n
    if n == 1:
        return Interval(1, mean, 0.0, -inf, inf)
    sd = sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = t_critical(n - 1) * sd / sqrt(n)
    return Interval(n, mean, sd, mean - half, mean + half)


def rate_upper_bound(hits: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper bound on a rate (Clopper-Pearson). With no data, 100%."""
    if not 0 <= hits <= n:
        raise ValueError(f"need 0 <= hits <= n, got {hits} of {n}")
    if hits == n:
        return 1.0

    def at_most_hits(p: float) -> float:
        return sum(
            exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log1p(-p))
            for i in range(hits + 1)
        )

    return _bisect(lambda p: (1 - confidence) - at_most_hits(p), 1e-12, 1 - 1e-12)
