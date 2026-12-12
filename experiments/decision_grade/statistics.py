"""Deterministic descriptive statistics used by every experiment runner."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def _values(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise ValueError("statistics require at least one value")
    if not np.all(np.isfinite(array)):
        raise ValueError("statistics require finite values")
    return array


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    seed: int,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval for the mean."""
    array = _values(values)
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least one")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if array.size == 1:
        value = float(array[0])
        return value, value

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    # Chunk the resampling to avoid a large n_resamples x n allocation.
    chunk = max(1, min(n_resamples, 1024))
    offset = 0
    while offset < n_resamples:
        count = min(chunk, n_resamples - offset)
        indices = rng.integers(0, array.size, size=(count, array.size))
        means[offset : offset + count] = array[indices].mean(axis=1)
        offset += count
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def paired_bootstrap_mean_ci(
    values: Iterable[float],
    references: Iterable[float],
    *,
    seed: int,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Return mean(value-reference) and its paired percentile interval."""
    left = _values(values)
    right = _values(references)
    if left.size != right.size:
        raise ValueError("paired samples must have the same length")
    differences = left - right
    low, high = bootstrap_mean_ci(
        differences, seed=seed, n_resamples=n_resamples, confidence=confidence,
    )
    return float(differences.mean()), low, high


def describe(
    values: Iterable[float],
    *,
    seed: int,
    n_resamples: int = 10_000,
) -> dict[str, float | int]:
    """Return the statistics required by the paper tables."""
    array = _values(values)
    low, high = bootstrap_mean_ci(array, seed=seed, n_resamples=n_resamples)
    result: dict[str, float | int] = {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "median": float(np.median(array)),
        "ci95_low": low,
        "ci95_high": high,
    }
    for percentile in (5, 10, 25, 75, 90, 95):
        result[f"p{percentile}"] = float(np.percentile(array, percentile))
    return result
