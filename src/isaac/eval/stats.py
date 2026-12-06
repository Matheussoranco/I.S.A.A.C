"""Statistics for the S5 and S6 targets (T04, #77).

The unit of analysis is the **task**, not the run. Repetitions of one task are
not independent samples of ISAAC's ability; they are noisy measurements of one
task. So each task's repetitions are averaged into a per-task pass rate first,
and every confidence interval resamples tasks.

- **S5**: mean per-task pass rate of ISAAC on the test split, 95% percentile
  bootstrap CI over tasks. Target: at least 70%.
- **S6**: mean paired difference ISAAC − ReAct over the same tasks, in
  percentage points, 95% percentile bootstrap CI over tasks, plus an exact (or
  seeded Monte Carlo) sign-flip permutation p-value. Target: at least 10 points
  with the CI's lower bound above 0.
- **Power**: with the observed spread of paired differences, the smallest
  effect a two-sided test at alpha 0.05 would detect with 80% power, and the
  number of tasks needed to detect 10 points (normal approximation).

Standard library only, and every random draw is seeded, so a report can be
recomputed bit for bit from saved runs.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

S5_TARGET = 0.70
S6_TARGET_POINTS = 10.0
_EXACT_SIGN_FLIP_MAX_N = 20


def per_task_rates(outcomes: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Average each task's scored repetitions; ``NOT_RUN`` is left out entirely."""
    scored: dict[str, list[float]] = defaultdict(list)
    for o in outcomes:
        if o.get("status") == "NOT_RUN":
            continue
        scored[str(o["task_id"])].append(1.0 if o.get("status") == "PASS" else 0.0)
    return {task: sum(v) / len(v) for task, v in scored.items() if v}


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return ``(mean, lower, upper)`` with a percentile bootstrap CI."""
    if not values:
        raise ValueError("no values")
    mean = sum(values) / len(values)
    if len(set(values)) == 1:
        return (mean, mean, mean)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    lo = means[int(math.floor((alpha / 2) * (n_boot - 1)))]
    hi = means[int(math.ceil((1 - alpha / 2) * (n_boot - 1)))]
    return (mean, lo, hi)


def paired_differences(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    """``a[t] - b[t]`` for every task scored in both, in sorted task order."""
    return {t: a[t] - b[t] for t in sorted(set(a) & set(b))}


def sign_flip_pvalue(diffs: Sequence[float], *, n_perm: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired permutation test of mean difference = 0.

    Exact enumeration of all ``2**n`` sign flips for up to 20 non-zero
    differences, seeded Monte Carlo above that.
    """
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        return 1.0
    observed = abs(sum(nonzero))
    tol = 1e-12
    n = len(nonzero)
    if n <= _EXACT_SIGN_FLIP_MAX_N:
        extreme = sum(
            1
            for signs in itertools.product((1, -1), repeat=n)
            if abs(sum(s * d for s, d in zip(signs, nonzero, strict=True))) >= observed - tol
        )
        return extreme / 2**n
    rng = random.Random(seed)
    extreme = sum(
        1
        for _ in range(n_perm)
        if abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) >= observed - tol
    )
    return (extreme + 1) / (n_perm + 1)


def power_analysis(
    diffs: Sequence[float], *, alpha: float = 0.05, power: float = 0.80
) -> dict[str, Any]:
    """Normal-approximation power for a paired mean difference."""
    n = len(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    z = statistics.NormalDist().inv_cdf(1 - alpha / 2) + statistics.NormalDist().inv_cdf(power)
    mde = z * sd / math.sqrt(n) if n else math.inf
    needed = math.ceil((z * sd / 0.10) ** 2) if sd > 0 else 1
    return {
        "n": n,
        "alpha": alpha,
        "power": power,
        "sd_of_differences": sd,
        "minimum_detectable_effect": mde,
        "minimum_detectable_effect_points": mde * 100,
        "n_for_10_points": needed,
    }


def _require_same(a: Mapping[str, Any], b: Mapping[str, Any], key: str) -> None:
    if a.get(key) != b.get(key):
        raise ValueError(f"runs differ in {key}: {a.get(key)!r} vs {b.get(key)!r}")


def s5_s6_report(
    isaac: Mapping[str, Any],
    react: Mapping[str, Any],
    *,
    seed: int = 0,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Compute S5 and S6 from two ``RepeatedSuiteReport.to_dict()`` payloads."""
    for key in ("suite_hash", "split", "model"):
        _require_same(isaac, react, key)

    isaac_rates = per_task_rates(isaac["outcomes"])
    react_rates = per_task_rates(react["outcomes"])
    if not isaac_rates:
        raise ValueError("ISAAC run has no scored tasks")

    s5_mean, s5_lo, s5_hi = bootstrap_mean_ci(list(isaac_rates.values()), seed=seed, n_boot=n_boot)
    diffs = paired_differences(isaac_rates, react_rates)
    values = list(diffs.values())
    if values:
        d_mean, d_lo, d_hi = bootstrap_mean_ci(values, seed=seed + 1, n_boot=n_boot)
        r_mean, r_lo, r_hi = bootstrap_mean_ci(
            [react_rates[t] for t in diffs], seed=seed + 2, n_boot=n_boot
        )
        p_value = sign_flip_pvalue(values, seed=seed)
        power = power_analysis(values)
    else:  # pragma: no cover - only when the two runs share no task
        d_mean = d_lo = d_hi = r_mean = r_lo = r_hi = math.nan
        p_value = math.nan
        power = {}

    return {
        "suite_hash": isaac["suite_hash"],
        "split": isaac["split"],
        "model": isaac["model"],
        "repetitions": {"isaac": isaac.get("repetitions"), "react": react.get("repetitions")},
        "seed": seed,
        "n_boot": n_boot,
        "S5": {
            "metric": "mean per-task pass rate, ISAAC",
            "estimate": s5_mean,
            "ci95": [s5_lo, s5_hi],
            "n_tasks": len(isaac_rates),
            "target": S5_TARGET,
            "meets_target": s5_mean >= S5_TARGET,
        },
        "react_baseline": {"estimate": r_mean, "ci95": [r_lo, r_hi], "n_tasks": len(diffs)},
        "S6": {
            "metric": "mean paired difference ISAAC - ReAct, percentage points",
            "estimate_points": d_mean * 100,
            "ci95_points": [d_lo * 100, d_hi * 100],
            "sign_flip_p_value": p_value,
            "n_tasks": len(diffs),
            "target_points": S6_TARGET_POINTS,
            "meets_target": bool(d_mean * 100 >= S6_TARGET_POINTS and d_lo > 0),
        },
        "power": power,
        "per_task": {
            t: {"isaac": isaac_rates[t], "react": react_rates[t], "diff": diffs[t]} for t in diffs
        },
    }
