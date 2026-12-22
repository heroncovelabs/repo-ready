"""Safe per-worker connection pool bounds for a PostgreSQL client fleet.

``size_connection_pool`` splits the connections a fleet of workers may open
between those workers.  The fleet-wide ceiling is the smaller of:

- the memory ceiling: ``floor(memory_budget_mb / per_connection_mb)``;
- the upstream ceiling: ``upstream_max_connections``.

Each worker then receives ``floor(ceiling / worker_count)`` connections as its
pool maximum, so the fleet can never exceed either ceiling.  The pool minimum
is the requested ``min_idle`` clamped to that maximum.  Sizing fails with a
``ValueError`` when the ceiling cannot give every worker one connection.

Only the Python standard library is used and no state is kept between calls,
so identical inputs always yield identical bounds, whether the sizer runs on a
public repo or a private repo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "LIMIT_MEMORY",
    "LIMIT_UPSTREAM",
    "PoolBounds",
    "size_connection_pool",
]

LIMIT_MEMORY = "memory"
LIMIT_UPSTREAM = "upstream"


@dataclass(frozen=True)
class PoolBounds:
    """Per-worker pool bounds and the fleet-wide totals behind them.

    ``limiting_factor`` is :data:`LIMIT_MEMORY` when the memory budget is the
    tighter ceiling and :data:`LIMIT_UPSTREAM` otherwise (including ties).
    """

    min_size: int
    max_size: int
    worker_count: int
    total_max: int
    memory_ceiling: int
    upstream_ceiling: int
    limiting_factor: str


def _check_int(value: object, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    return value


def _check_positive_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return value


def size_connection_pool(
    worker_count: int,
    memory_budget_mb: float,
    per_connection_mb: float,
    upstream_max_connections: int,
    min_idle: int = 1,
) -> PoolBounds:
    """Return safe per-worker pool bounds for ``worker_count`` workers.

    ``memory_budget_mb`` is the memory the fleet may spend on connections and
    ``per_connection_mb`` the cost of one connection.  ``upstream_max_connections``
    is the most connections the upstream server accepts from this fleet.
    ``min_idle`` is the desired per-worker minimum and is clamped to the
    computed maximum.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    out-of-range inputs or when the ceiling is below ``worker_count``.
    """
    _check_int(worker_count, "worker_count", minimum=1)
    budget = _check_positive_number(memory_budget_mb, "memory_budget_mb")
    per_connection = _check_positive_number(per_connection_mb, "per_connection_mb")
    _check_int(upstream_max_connections, "upstream_max_connections", minimum=1)
    _check_int(min_idle, "min_idle", minimum=0)

    memory_ceiling = math.floor(budget / per_connection)
    if memory_ceiling < upstream_max_connections:
        ceiling, limiting_factor = memory_ceiling, LIMIT_MEMORY
    else:
        ceiling, limiting_factor = upstream_max_connections, LIMIT_UPSTREAM

    max_size = ceiling // worker_count
    if max_size < 1:
        raise ValueError(
            f"{limiting_factor} ceiling of {ceiling} connections cannot give "
            f"each of {worker_count} workers one connection"
        )

    return PoolBounds(
        min_size=min(min_idle, max_size),
        max_size=max_size,
        worker_count=worker_count,
        total_max=max_size * worker_count,
        memory_ceiling=memory_ceiling,
        upstream_ceiling=upstream_max_connections,
        limiting_factor=limiting_factor,
    )
