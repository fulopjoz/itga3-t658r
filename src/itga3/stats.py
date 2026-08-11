"""Small-sample statistics reported in the manuscript."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike


def hedges_g(group_a: ArrayLike, group_b: ArrayLike) -> float:
    """Calculate bias-corrected Hedges' *g* as mean(group_a)-mean(group_b)."""
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError("Hedges' g requires at least two observations per group")
    degrees_freedom = a.size + b.size - 2
    pooled_variance = (
        (a.size - 1) * np.var(a, ddof=1) + (b.size - 1) * np.var(b, ddof=1)
    ) / degrees_freedom
    correction = 1.0 - 3.0 / (4.0 * degrees_freedom - 1.0)
    return float(correction * (np.mean(a) - np.mean(b)) / np.sqrt(pooled_variance))


def exact_permutation_p(group_a: ArrayLike, group_b: ArrayLike) -> tuple[float, int, int]:
    """Exhaustively enumerate an absolute mean-difference permutation test.

    Returns
    -------
    p_value, extreme_count, enumeration_count
        The exact tail proportion and its numerator and denominator.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    pooled = np.concatenate([a, b])
    observed = abs(float(np.mean(a) - np.mean(b)))
    extreme = 0
    total = 0
    indices = np.arange(pooled.size)
    tolerance = np.finfo(float).eps * max(1.0, observed) * 16
    for selected_tuple in combinations(indices, a.size):
        selected = np.fromiter(selected_tuple, dtype=int)
        mask = np.ones(pooled.size, dtype=bool)
        mask[selected] = False
        statistic = abs(float(np.mean(pooled[selected]) - np.mean(pooled[mask])))
        total += 1
        if statistic >= observed - tolerance:
            extreme += 1
    return extreme / total, extreme, total
