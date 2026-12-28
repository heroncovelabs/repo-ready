"""SLA window utility (variant d28b-036): uptime, downtime budgets and breaches.

A service's availability is described by status events.  Each event is a
timestamp (seconds, finite number) and a status, either ``"up"`` or ``"down"``.
An event's status holds from its timestamp until the next event::

    [{"timestamp": 0, "status": "up"}, {"timestamp": 60, "status": "down"}]

Public functions:

* ``compute_uptime`` - uptime percentage and up/down seconds over a window.
* ``rolling_uptime`` - uptime percentage for fixed-size windows stepping
  through an observation period.
* ``downtime_budget_s`` / ``evaluate_budget`` - allowed downtime for a target
  availability and how much of that budget an observation period consumed.
* ``breach_windows`` - maximal intervals during which some sliding window of
  fixed length has uptime below the target.

Rules:

* The observation period ``[start, end)`` must be covered by the events, i.e.
  the earliest event must not be later than ``start``. Otherwise the state of
  the service is unknown and ``ValueError`` is raised.
* Events are sorted by ``(timestamp, status)`` with ``"down"`` before ``"up"``,
  so the result never depends on input order. For duplicate timestamps the
  ``"up"`` event wins (the earlier one covers zero time).
* Malformed inputs raise ``ValueError`` (bad values) or ``TypeError`` (wrong
  types). Messages identify the argument or index only and never echo values.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "BreachWindow",
    "BudgetStatus",
    "RollingPoint",
    "StatusEvent",
    "UptimeReport",
    "breach_windows",
    "compute_uptime",
    "downtime_budget_s",
    "evaluate_budget",
    "normalize_events",
    "rolling_uptime",
]

UP = "up"
DOWN = "down"
_STATUSES = frozenset({UP, DOWN})
_EPS = 1e-9
_PERCENT_SCALE = 100.0

EventLike = Union["StatusEvent", Mapping[str, Any]]


@dataclass(frozen=True)
class StatusEvent:
    """A status change: the service is ``status`` from ``timestamp`` onwards."""

    timestamp: float
    status: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite_number(self.timestamp, "timestamp"))
        if not isinstance(self.status, str):
            raise TypeError("status must be a string")
        if self.status not in _STATUSES:
            raise ValueError("status must be 'up' or 'down'")


@dataclass(frozen=True)
class UptimeReport:
    """Uptime over ``[start, end)``; ``up_s + down_s == observed_s``."""

    start: float
    end: float
    observed_s: float
    up_s: float
    down_s: float
    uptime_percent: float


@dataclass(frozen=True)
class RollingPoint:
    """Uptime over one fixed-size window ``[window_start, window_end)``."""

    window_start: float
    window_end: float
    uptime_percent: float


@dataclass(frozen=True)
class BudgetStatus:
    """Downtime budget for ``target_percent`` over an observation period."""

    target_percent: float
    allowed_s: float
    consumed_s: float
    remaining_s: float
    exhausted: bool


@dataclass(frozen=True)
class BreachWindow:
    """Maximal interval ``[start, end)`` where a sliding window is below target.

    ``min_uptime_percent`` is the lowest uptime of any sliding window whose
    start lies within the breach interval.
    """

    start: float
    end: float
    min_uptime_percent: float


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite_number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return result


def _target_percent(value: object) -> float:
    result = _finite_number(value, "target_percent")
    if not 0 < result <= _PERCENT_SCALE:
        raise ValueError("target_percent must be in (0, 100]")
    return result


def _period(start: object, end: object) -> tuple[float, float]:
    s = _finite_number(start, "start")
    e = _finite_number(end, "end")
    if e <= s:
        raise ValueError("end must be greater than start")
    return s, e


def _coerce_event(item: object, index: int) -> StatusEvent:
    if isinstance(item, StatusEvent):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"event at index {index} must be a StatusEvent or mapping")
    missing = {"timestamp", "status"} - set(item.keys())
    if missing:
        raise ValueError(f"event at index {index} is missing required keys")
    unknown = set(item.keys()) - {"timestamp", "status"}
    if unknown:
        raise ValueError(f"event at index {index} has unknown keys")
    try:
        return StatusEvent(timestamp=item["timestamp"], status=item["status"])
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"event at index {index}: {exc}") from None


def normalize_events(events: Iterable[EventLike]) -> tuple[StatusEvent, ...]:
    """Validate events and return them sorted deterministically.

    Accepts ``StatusEvent`` objects or mappings with exactly the keys
    ``timestamp`` and ``status``. Raises ``ValueError`` when no events are given.
    """
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError("events must be an iterable of status events")
    coerced = [_coerce_event(item, i) for i, item in enumerate(events)]
    if not coerced:
        raise ValueError("at least one status event is required")
    # "down" < "up" lexicographically, so for equal timestamps "up" sorts last
    # and wins as the state that holds from that instant.
    coerced.sort(key=lambda ev: (ev.timestamp, ev.status))
    return tuple(coerced)


def _require_covered(events: Sequence[StatusEvent], start: float) -> None:
    if events[0].timestamp > start:
        raise ValueError("status events do not cover the start of the window")


# ---------------------------------------------------------------------------
# Timeline internals
# ---------------------------------------------------------------------------

_Piece = tuple[float, float, bool]  # (low, high, is_down)


def _timeline(events: Sequence[StatusEvent]) -> list[_Piece]:
    """Return contiguous pieces covering ``[events[0].timestamp, inf)``."""
    pieces: list[_Piece] = []
    for current, nxt in zip(events, events[1:]):
        pieces.append((current.timestamp, nxt.timestamp, current.status == DOWN))
    last = events[-1]
    pieces.append((last.timestamp, math.inf, last.status == DOWN))
    return pieces


def _down_in(pieces: Sequence[_Piece], low: float, high: float) -> float:
    """Seconds of downtime inside ``[low, high)``."""
    total = 0.0
    for p_low, p_high, is_down in pieces:
        if not is_down:
            continue
        overlap = min(p_high, high) - max(p_low, low)
        if overlap > 0:
            total += overlap
    return total


def _percent(up_s: float, observed_s: float) -> float:
    return up_s / observed_s * _PERCENT_SCALE


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_uptime(events: Iterable[EventLike], start: object, end: object) -> UptimeReport:
    """Uptime percentage over ``[start, end)``."""
    s, e = _period(start, end)
    ordered = normalize_events(events)
    _require_covered(ordered, s)
    pieces = _timeline(ordered)
    observed = e - s
    down = _down_in(pieces, s, e)
    up = observed - down
    return UptimeReport(
        start=s,
        end=e,
        observed_s=observed,
        up_s=up,
        down_s=down,
        uptime_percent=_percent(up, observed),
    )


def rolling_uptime(
    events: Iterable[EventLike],
    start: object,
    end: object,
    window_s: object,
    step_s: object,
) -> tuple[RollingPoint, ...]:
    """Uptime for each window of ``window_s`` seconds, advancing by ``step_s``.

    Only windows lying entirely inside ``[start, end]`` are reported. Returns an
    empty tuple when ``window_s`` is longer than the observation period.
    """
    s, e = _period(start, end)
    width = _positive(window_s, "window_s")
    step = _positive(step_s, "step_s")
    ordered = normalize_events(events)
    _require_covered(ordered, s)
    if width > e - s + _EPS:
        return ()
    pieces = _timeline(ordered)
    count = math.floor((e - s - width) / step + _EPS) + 1
    points = []
    for i in range(count):
        ws = s + i * step
        we = ws + width
        down = _down_in(pieces, ws, we)
        points.append(RollingPoint(ws, we, _percent(width - down, width)))
    return tuple(points)


def downtime_budget_s(target_percent: object, period_s: object) -> float:
    """Seconds of downtime allowed for ``target_percent`` over ``period_s``."""
    target = _target_percent(target_percent)
    period = _positive(period_s, "period_s")
    return period * (_PERCENT_SCALE - target) / _PERCENT_SCALE


def evaluate_budget(
    events: Iterable[EventLike],
    start: object,
    end: object,
    target_percent: object,
) -> BudgetStatus:
    """Compare downtime in ``[start, end)`` with the budget for the period."""
    s, e = _period(start, end)
    target = _target_percent(target_percent)
    ordered = normalize_events(events)
    _require_covered(ordered, s)
    allowed = downtime_budget_s(target, e - s)
    consumed = _down_in(_timeline(ordered), s, e)
    remaining = allowed - consumed
    return BudgetStatus(
        target_percent=target,
        allowed_s=allowed,
        consumed_s=consumed,
        remaining_s=remaining,
        exhausted=remaining < -_EPS,
    )


def breach_windows(
    events: Iterable[EventLike],
    start: object,
    end: object,
    target_percent: object,
    window_s: object,
) -> tuple[BreachWindow, ...]:
    """Maximal intervals where a ``window_s`` sliding window is below target.

    A sliding window ``[t, t + window_s)`` breaches when its downtime exceeds
    ``window_s * (100 - target_percent) / 100``. Downtime is piecewise linear in
    ``t``, so the exact breach set is found from the breakpoints (event times
    and event times minus ``window_s``) without sampling. Adjacent breach
    intervals are merged. Returns an empty tuple when ``window_s`` is longer
    than the observation period or nothing breaches.
    """
    s, e = _period(start, end)
    target = _target_percent(target_percent)
    width = _positive(window_s, "window_s")
    ordered = normalize_events(events)
    _require_covered(ordered, s)
    last_start = e - width
    if last_start < s - _EPS:
        return ()
    last_start = max(last_start, s)
    pieces = _timeline(ordered)
    allowed = width * (_PERCENT_SCALE - target) / _PERCENT_SCALE

    def downtime(t: float) -> float:
        return _down_in(pieces, t, t + width)

    candidates = {s, last_start}
    for ev in ordered:
        for t in (ev.timestamp, ev.timestamp - width):
            if s <= t <= last_start:
                candidates.add(t)
    points = sorted(candidates)
    values = {t: downtime(t) for t in points}

    raw: list[tuple[float, float]] = []

    def add(lo: float, hi: float) -> None:
        if hi - lo > _EPS:
            raw.append((lo, hi))

    for a, b in zip(points, points[1:]):
        fa, fb = values[a], values[b]
        a_over = fa > allowed + _EPS
        b_over = fb > allowed + _EPS
        if a_over and b_over:
            add(a, b)
        elif a_over or b_over:
            # Linear within [a, b]; find the crossing with the allowed level.
            cross = a + (allowed - fa) / (fb - fa) * (b - a)
            cross = min(max(cross, a), b)
            if a_over:
                add(a, cross)
            else:
                add(cross, b)
    if len(points) == 1:
        # Only one sliding window exists (window fills the period); it is its
        # own zero-length breach interval when it is over the allowance.
        if values[points[0]] > allowed + _EPS:
            return (
                BreachWindow(
                    start=points[0],
                    end=points[0],
                    min_uptime_percent=_percent(width - values[points[0]], width),
                ),
            )
        return ()
    if not raw:
        return ()

    merged: list[list[float]] = []
    for lo, hi in raw:
        if merged and lo <= merged[-1][1] + _EPS:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    result = []
    for lo, hi in merged:
        inside = [t for t in points if lo - _EPS <= t <= hi + _EPS]
        probes = set(inside) | {lo, hi}
        worst = max(downtime(t) for t in probes)
        result.append(
            BreachWindow(
                start=lo,
                end=hi,
                min_uptime_percent=_percent(width - worst, width),
            )
        )
    return tuple(result)
