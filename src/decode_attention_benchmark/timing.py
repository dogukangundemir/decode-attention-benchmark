"""Repeated wall-clock timing with robust summary statistics."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimingSummary:
    """Durations in seconds; the spread is the interquartile range divided by the median."""

    median_s: float
    p25_s: float
    p75_s: float
    min_s: float
    max_s: float
    repeats: int
    relative_iqr: float


def summarize(samples: Sequence[float]) -> TimingSummary:
    """Summarize a non-empty sequence of durations in seconds."""
    values = np.asarray(samples, dtype=np.float64)
    median = float(np.median(values))
    p25, p75 = (float(x) for x in np.percentile(values, [25.0, 75.0]))
    low, high = float(values.min()), float(values.max())
    return TimingSummary(median, p25, p75, low, high, len(samples), (p75 - p25) / median)


def measure(
    function: Callable[[], object], warmup: int, min_repeats: int, max_repeats: int, seconds: float
) -> TimingSummary:
    """Time calls after a warm-up until ``min_repeats`` and ``seconds`` or ``max_repeats``."""
    for _ in range(warmup):
        function()
    samples: list[float] = []
    while len(samples) < max_repeats:
        start = time.perf_counter_ns()
        function()
        samples.append((time.perf_counter_ns() - start) * 1e-9)
        if len(samples) >= min_repeats and sum(samples) >= seconds:
            break
    return summarize(samples)
