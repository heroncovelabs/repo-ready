"""Min-max score normalization (stdlib only)."""

from __future__ import annotations

import math
from typing import Iterable, List


def normalize_scores(values: Iterable[float]) -> List[float]:
    """Map values to [0.0, 1.0] using min-max scaling.

    Returns [] for empty input and [1.0] * n when all values are equal.
    Raises ValueError if any value is NaN or infinite.
    """
    nums = [float(v) for v in values]
    if not nums:
        return []
    for v in nums:
        if not math.isfinite(v):
            raise ValueError(f"non-finite score: {v!r}")
    lo = min(nums)
    hi = max(nums)
    if lo == hi:
        return [1.0] * len(nums)
    span = hi - lo
    if math.isinf(span):
        # Avoid overflow with extreme magnitudes by halving first.
        half_lo = lo / 2
        half_span = hi / 2 - half_lo
        return [min(1.0, max(0.0, (v / 2 - half_lo) / half_span)) for v in nums]
    return [min(1.0, max(0.0, (v - lo) / span)) for v in nums]
