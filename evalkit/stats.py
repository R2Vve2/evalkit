"""Statistics that keep eval conclusions honest.

A 4-point accuracy gain on 50 questions is often noise. `bootstrap_ci` gives a confidence
interval for a mean; `paired_bootstrap` and `mcnemar` test whether model B really beats
model A *on the same cases* (paired tests are far more sensitive than comparing two means).
"""

from __future__ import annotations

import math
import random


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(xs: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(alpha / 2 * n_boot)], means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """Resample cases (keeping each case's A and B scores together)."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and of equal length")
    rng = random.Random(seed)
    n = len(a)
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    p_b_better = sum(d > 0 for d in boots) / n_boot
    return {"mean_diff": mean(diffs), "ci95": (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]),
            "p_b_better": p_b_better}


def mcnemar(a_pass: list[bool], b_pass: list[bool]) -> dict:
    """Exact McNemar test on discordant pairs: only cases where exactly one model passes carry
    information. Two-sided p-value from Binomial(n_discordant, 0.5)."""
    b_only = sum((not x) and y for x, y in zip(a_pass, b_pass, strict=True))
    a_only = sum(x and (not y) for x, y in zip(a_pass, b_pass, strict=True))
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only": a_only, "b_only": b_only, "p_value": min(1.0, 2 * tail)}


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    idx = (len(s) - 1) * q
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)
