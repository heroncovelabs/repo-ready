"""Deterministic rolling clearing statistics for anonymized public tape rows.

Each row is a mapping describing one clearing event taken from a public repo
tape::

    {"seq": 1, "price": 10.0, "offered": 5.0, "filled": 4.0, "latency_s": 1.5}

``seq`` is an integer ordering key, ``price`` is a finite positive number,
``offered`` a finite positive quantity, ``filled`` a finite quantity between
zero and ``offered`` and ``latency_s`` a finite non-negative delivery latency.
``analyze_tape`` sorts rows by ``seq`` and reports, for each row, the rolling
median price, rolling fill rate (filled / offered over the window) and rolling
median latency.  Invalid rows are skipped and counted; input values are never
echoed into error messages.  Output is independent of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_WINDOW = 3


@dataclass(frozen=True)
class TapeRow:
    """One validated tape row."""

    seq: int
    price: float
    offered: float
    filled: float
    latency_s: float


@dataclass(frozen=True)
class RollingPoint:
    """Rolling statistics ending at one tape row."""

    seq: int
    window_size: int
    median_price: float
    fill_rate: float
    median_latency_s: float


@dataclass(frozen=True)
class TapeReport:
    """Rolling points plus accepted and skipped row counts."""

    points: tuple[RollingPoint, ...]
    accepted: int
    skipped: int


def median(values: Sequence[float]) -> float:
    """Return the median of a non-empty sequence of numbers."""
    if not values:
        raise ValueError("median requires at least one value")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def parse_row(row: Any) -> TapeRow | None:
    """Validate one raw row, returning ``None`` when it is malformed."""
    if not isinstance(row, Mapping):
        return None
    seq = row.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int):
        return None
    price = _number(row.get("price"))
    offered = _number(row.get("offered"))
    filled = _number(row.get("filled"))
    latency = _number(row.get("latency_s"))
    if price is None or offered is None or filled is None or latency is None:
        return None
    if price <= 0 or offered <= 0 or latency < 0:
        return None
    if filled < 0 or filled > offered:
        return None
    return TapeRow(seq, price, offered, filled, latency)


def analyze_tape(rows: Sequence[Any], window: int = DEFAULT_WINDOW) -> TapeReport:
    """Compute rolling median price, fill rate and median latency.

    ``window`` is the maximum number of most recent valid rows per point.
    Early points use the rows available so far.  Raises ``ValueError`` for a
    non-positive or non-integer window.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    parsed = [r for r in (parse_row(x) for x in rows) if r is not None]
    skipped = len(rows) - len(parsed)
    parsed.sort(key=lambda r: (r.seq, r.price, r.offered, r.filled, r.latency_s))
    points: list[RollingPoint] = []
    for i, row in enumerate(parsed):
        chunk = parsed[max(0, i - window + 1) : i + 1]
        offered = math.fsum(r.offered for r in chunk)
        filled = math.fsum(r.filled for r in chunk)
        points.append(
            RollingPoint(
                seq=row.seq,
                window_size=len(chunk),
                median_price=median([r.price for r in chunk]),
                fill_rate=filled / offered,
                median_latency_s=median([r.latency_s for r in chunk]),
            )
        )
    return TapeReport(tuple(points), len(parsed), skipped)
