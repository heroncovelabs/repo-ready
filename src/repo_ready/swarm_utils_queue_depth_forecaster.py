"""Forecast how many hours of work remain in a card queue.

Inputs
------
* ``pending_cards`` -- cards still waiting in the queue (non-negative int).
* ``concurrency`` -- cards worked on in parallel (positive int).
* ``median_completion_minutes`` -- median wall-clock minutes per card
  (positive, finite int or float).

Model
-----
Cards are processed in waves of ``concurrency`` slots, each wave taking the
median completion time::

    waves          = ceil(pending_cards / concurrency)
    runway_hours   = waves * median_completion_minutes / 60
    cards_per_hour = concurrency * 60 / median_completion_minutes

The forecast is the same for a public repo or private repo queue, and for
Graded or ungraded cards; the scope only labels the rendered summary.  Hours
and rates are rounded to two decimal places.  Only the Python standard
library is used and the result is fully deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "QUEUE_SCOPES",
    "QueueRunwayForecast",
    "forecast_queue_runway",
    "render_runway_summary",
]

QUEUE_SCOPES = ("public repo", "private repo")
_SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class QueueRunwayForecast:
    """Remaining queue runway derived from depth, concurrency and median time."""

    pending_cards: int
    concurrency: int
    median_completion_minutes: float
    waves: int
    runway_hours: float
    cards_per_hour: float


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_positive_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return number


def forecast_queue_runway(
    pending_cards: int,
    concurrency: int,
    median_completion_minutes: float,
) -> QueueRunwayForecast:
    """Estimate hours until ``pending_cards`` drain at the given concurrency.

    Raises :class:`TypeError` for non-numeric inputs (booleans included) and
    :class:`ValueError` for negative depth, non-positive concurrency, or a
    non-positive or non-finite median completion time.
    """
    pending = _require_int("pending_cards", pending_cards, 0)
    slots = _require_int("concurrency", concurrency, 1)
    median = _require_positive_number("median_completion_minutes", median_completion_minutes)

    waves = -(-pending // slots)
    return QueueRunwayForecast(
        pending_cards=pending,
        concurrency=slots,
        median_completion_minutes=median,
        waves=waves,
        runway_hours=round(waves * median / 60, 2),
        cards_per_hour=round(slots * 60 / median, 2),
    )


def render_runway_summary(forecast: QueueRunwayForecast, scope: str = "public repo") -> str:
    """Render a short plain-text runway summary for a public repo or private repo queue."""
    if scope not in QUEUE_SCOPES:
        raise ValueError(f"scope must be one of {QUEUE_SCOPES}, got {scope!r}")
    return "\n".join(
        [
            f"Queue runway ({scope})",
            f"Pending cards: {forecast.pending_cards}",
            f"Concurrency: {forecast.concurrency}",
            f"Median completion: {forecast.median_completion_minutes:.2f} min",
            f"Waves remaining: {forecast.waves}",
            f"Throughput: {forecast.cards_per_hour:.2f} cards/hour",
            f"Runway: {forecast.runway_hours:.2f} hours",
            f"-- {_SIGNATURE}",
        ]
    )
