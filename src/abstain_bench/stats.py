"""Statistical intervals and exact paired McNemar tests for binary outcomes."""
from __future__ import annotations

import math
import random


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """95% Wilson score interval in probability units [0.0, 1.0]. Returns None when n <= 0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial count k={k}, n={n}")
    if n == 0:
        return None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, min(1.0, center - half))
    hi = max(0.0, min(1.0, center + half))
    return (lo, hi)


def _exact_mcnemar_two_sided(b: int, c: int) -> float | None:
    """Exact two-sided binomial McNemar p-value on discordant counts (b, c)."""
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(m, i) * 0.5^m in log-space / stable recurrence to avoid overflow for large m
    log2_m = m * math.log(2.0)
    tail = 0.0
    lg_m = math.lgamma(m + 1)
    for i in range(k + 1):
        log_prob = lg_m - math.lgamma(i + 1) - math.lgamma(m - i + 1) - log2_m
        tail += math.exp(log_prob)
    return min(1.0, 2.0 * tail)


def paired_binary(
    a: list[int],
    b: list[int],
    seed: int = 11,
    bootstraps: int = 2000,
) -> dict:
    """Paired binary difference delta = mean(a) - mean(b) in probability units [-1.0, 1.0],
    with percentile bootstrap 95% CI over paired items and exact two-sided McNemar test.
    """
    if len(a) != len(b):
        raise ValueError(f"Paired series must have equal length ({len(a)} != {len(b)})")
    if bootstraps <= 0:
        raise ValueError("bootstraps must be positive")
    for seq_name, seq in (("a", a), ("b", b)):
        for v in seq:
            if v not in (0, 1) or isinstance(v, bool) and v not in (False, True):
                if v not in (0, 1):
                    raise ValueError(f"Non-binary entry in {seq_name}: {v!r}")
    n = len(a)
    if n == 0:
        return {
            "n": 0,
            "delta": None,
            "ci95": None,
            "a_only": 0,
            "b_only": 0,
            "p_exact": None,
        }
    diffs_item = [int(ai) - int(bi) for ai, bi in zip(a, b)]
    delta = sum(diffs_item) / n
    a_only = sum(1 for ai, bi in zip(a, b) if ai == 1 and bi == 0)
    b_only = sum(1 for ai, bi in zip(a, b) if ai == 0 and bi == 1)
    p_exact = _exact_mcnemar_two_sided(a_only, b_only)

    if a_only == 0 and b_only == 0:
        return {
            "n": n,
            "delta": 0.0,
            "ci95": [0.0, 0.0],
            "a_only": 0,
            "b_only": 0,
            "p_exact": 1.0,
        }

    rng = random.Random(seed)
    boot_means = []
    randrange = rng.randrange
    for _ in range(bootstraps):
        s = 0
        for _ in range(n):
            s += diffs_item[randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, min(bootstraps - 1, int(0.025 * bootstraps)))
    hi_idx = max(0, min(bootstraps - 1, int(0.975 * bootstraps)))
    return {
        "n": n,
        "delta": delta,
        "ci95": [boot_means[lo_idx], boot_means[hi_idx]],
        "a_only": a_only,
        "b_only": b_only,
        "p_exact": p_exact,
    }
