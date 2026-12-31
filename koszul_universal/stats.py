"""
Statistical auditing utilities for circuit-level QEC and spectator crosstalk experiments.

Enforces clear separation between:
  - Block-level failure counts (independent experimental units = Monte Carlo shots)
  - Individual logical failure sums (clustered within each shot; NOT independent Bernoulli trials)
  - Exact one-sided binomial upper bounds for zero-failure observations: 1 - alpha^(1/N)
  - Two-sided Wilson score intervals and Newcombe-Wilson risk-difference CIs
"""
from __future__ import annotations

import math
from typing import Any

from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact, norm


def exact_zero_upper_bound(n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) binomial upper bound when 0 failures occur in n independent trials."""
    if n <= 0:
        raise ValueError("n must be positive")
    return 1.0 - (alpha ** (1.0 / float(n)))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Two-sided Wilson score confidence interval (rate, lo, hi)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n")
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return p, lo, hi


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval (lo, hi)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def risk_difference_ci(
    k1: int, n1: int, k2: int, n2: int, alpha: float = 0.05
) -> dict[str, Any]:
    """
    Newcombe-Wilson two-sided confidence interval for risk difference (p1 - p2)
    alongside exact two-sided Fisher p-value.
    """
    p1, l1, u1 = wilson_ci(k1, n1, alpha=alpha)
    p2, l2, u2 = wilson_ci(k2, n2, alpha=alpha)
    diff = p1 - p2
    delta_lo = math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    delta_hi = math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    _, p_fisher = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    return {
        "k1": int(k1),
        "n1": int(n1),
        "p1": p1,
        "k2": int(k2),
        "n2": int(n2),
        "p2": p2,
        "risk_diff": diff,
        "ci95_newcombe": (max(-1.0, diff - delta_lo), min(1.0, diff + delta_hi)),
        "fisher_p_two_sided": float(p_fisher),
    }


def summarize_spectator_record(
    label: str,
    shots: int,
    failed_blocks: int,
    n_spectators: int,
    failed_logicals: int | None = None,
    basis: str | None = None,
    d: int | None = None,
    window: int | None = None,
) -> dict[str, Any]:
    """
    Build a cluster-aware spectator summary separating independent shot/block units
    from clustered per-logical sums.
    """
    rate, w_lo, w_hi = wilson_ci(failed_blocks, shots)
    cp_lo, cp_hi = clopper_pearson_ci(failed_blocks, shots)
    one_sided_95_ub = exact_zero_upper_bound(shots, alpha=0.05) if failed_blocks == 0 else None
    mean_burst_given_fail = (
        (failed_logicals / failed_blocks)
        if (failed_logicals is not None and failed_blocks > 0)
        else None
    )
    marginal_logical_rate = (
        (failed_logicals / (shots * n_spectators))
        if failed_logicals is not None
        else None
    )
    return {
        "label": label,
        "basis": basis,
        "d": d,
        "window": window,
        "shots": int(shots),
        "n_spectators": int(n_spectators),
        "failed_blocks": int(failed_blocks),
        "block_rate": rate,
        "block_wilson_ci95": (w_lo, w_hi),
        "block_clopper_pearson_ci95": (cp_lo, cp_hi),
        "block_exact_onesided_95_ub": one_sided_95_ub,
        "failed_logicals": int(failed_logicals) if failed_logicals is not None else None,
        "logical_observations_clustered": int(shots * n_spectators),
        "marginal_logical_rate_clustered": marginal_logical_rate,
        "mean_logicals_per_failed_block": mean_burst_given_fail,
        "clustering_note": (
            "Spectator logical failures within a single shot are correlated; "
            "block-level failure rate (denominator = shots) is the primary independent unit."
        ),
    }
