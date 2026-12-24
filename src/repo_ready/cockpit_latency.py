"""Latency percentile summary for cockpit dashboards.

``summarize_latency`` takes a list of latency samples in milliseconds and
returns ``count``, ``min_ms``, ``p50_ms``, ``p95_ms`` and ``max_ms``.
Percentiles use linear interpolation between closest ranks over the sorted
samples.  Empty input yields zeros for every field.  Negative, non-finite
(NaN or infinite) and non-numeric samples are rejected.  Only the standard
library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def summarize_latency(samples_ms: Sequence[float]) -> dict[str, Any]:
    """Summarise latency samples (milliseconds) into a percentile dict.

    Returns a dict with keys ``count`` (int), ``min_ms``, ``p50_ms``,
    ``p95_ms`` and ``max_ms`` (floats).  An empty list gives ``count`` 0 and
    all latency fields ``0.0``.

    Raises ``TypeError`` if ``samples_ms`` is not a list-like sequence or a
    sample is not a real number (bools are rejected), and ``ValueError`` if a
    sample is negative, NaN or infinite.
    """
    if isinstance(samples_ms, (str, bytes)) or not isinstance(samples_ms, Sequence):
        raise TypeError("samples_ms must be a sequence of numbers")

    values: list[float] = []
    for sample in samples_ms:
        if isinstance(sample, bool) or not isinstance(sample, (int, float)):
            raise TypeError("latency samples must be real numbers")
        value = float(sample)
        if not math.isfinite(value):
            raise ValueError("latency samples must be finite")
        if value < 0:
            raise ValueError("latency samples must be non-negative")
        values.append(value)

    if not values:
        return {"count": 0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}

    values.sort()
    return {
        "count": len(values),
        "min_ms": values[0],
        "p50_ms": _percentile(values, 0.50),
        "p95_ms": _percentile(values, 0.95),
        "max_ms": values[-1],
    }


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile of non-empty ``sorted_values``."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight
