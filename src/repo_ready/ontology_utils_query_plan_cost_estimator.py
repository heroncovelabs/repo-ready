"""Bounded read-cost estimation for semantic view queries.

The estimate multiplies the row count of each source by the combined
selectivity of its filters, clamps the result to a hard row bound, and
prices the rows with a fixed per-row cost.  Filter selectivities are
assumed independent.  Works for a public repo or a private repo alike and
uses only the standard library, so identical input yields identical output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "CostEstimate",
    "DEFAULT_COST_PER_ROW",
    "DEFAULT_MAX_ROWS",
    "combined_selectivity",
    "estimate_read_cost",
]

DEFAULT_COST_PER_ROW = 1.0
DEFAULT_MAX_ROWS = 1_000_000


@dataclass(frozen=True)
class CostEstimate:
    """Result of a read-cost estimate."""

    estimated_rows: int
    cost: float
    selectivity: float
    bounded: bool


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def combined_selectivity(selectivities: Sequence[float]) -> float:
    """Multiply independent filter selectivities, each within [0, 1]."""
    result = 1.0
    for index, value in enumerate(selectivities):
        number = _check_number(value, f"selectivities[{index}]")
        if number < 0.0 or number > 1.0:
            raise ValueError(f"selectivities[{index}] must be between 0 and 1")
        result *= number
    return result


def estimate_read_cost(
    row_counts: Sequence[int],
    selectivities: Sequence[float] = (),
    *,
    cost_per_row: float = DEFAULT_COST_PER_ROW,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> CostEstimate:
    """Estimate rows read and cost for a query over the given sources.

    ``row_counts`` are non-negative integers, one per source; ``selectivities``
    are filter selectivities in [0, 1] applied to the total.  The estimated
    rows are rounded up and never exceed ``max_rows``; ``bounded`` reports
    whether that cap was applied.
    """
    total = 0
    for index, count in enumerate(row_counts):
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"row_counts[{index}] must be an integer")
        if count < 0:
            raise ValueError(f"row_counts[{index}] must be non-negative")
        total += count
    price = _check_number(cost_per_row, "cost_per_row")
    if price < 0.0:
        raise ValueError("cost_per_row must be non-negative")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int):
        raise TypeError("max_rows must be an integer")
    if max_rows < 0:
        raise ValueError("max_rows must be non-negative")
    selectivity = combined_selectivity(selectivities)
    rows = math.ceil(total * selectivity)
    bounded = rows > max_rows
    if bounded:
        rows = max_rows
    return CostEstimate(rows, rows * price, selectivity, bounded)
