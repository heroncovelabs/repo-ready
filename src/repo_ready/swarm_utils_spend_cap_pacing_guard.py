"""Intraday spend pacing against daily, timezone-anchored caps.

A :class:`DailyCap` limits spend per local day.  The day is anchored in a
timezone (any :class:`datetime.tzinfo`, e.g. ``zoneinfo.ZoneInfo``) and may
start at any local wall-clock time (``day_start``).  :func:`evaluate_pacing`
sums the :class:`SpendEvent` records that fall inside the current day window
and compares them with a linear pace: at a fraction *f* of the day, a spend of
``f * cap`` is exactly on pace.

The resulting :class:`PacingReport` states how much of the cap remains, how
much may be spent right now without running ahead of pace, and a status of
``"on_pace"``, ``"ahead_of_pace"`` or ``"exhausted"``.  The same guard applies
to public repo and private repo work, Graded or not.

All amounts are integers in minor currency units (for example cents) and all
arithmetic is exact integer arithmetic, so results are deterministic.  Day
lengths are measured in absolute time, so days that span a DST change are 23
or 25 hours long.  Every datetime passed in must be timezone-aware.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo

STATUS_ON_PACE = "on_pace"
STATUS_AHEAD = "ahead_of_pace"
STATUS_EXHAUSTED = "exhausted"

_BPS = 10_000
_SIGNATURE = "The Ormas team"


class SpendPacingError(ValueError):
    """Raised for malformed caps, events, or evaluation inputs."""


def _require_aware(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise SpendPacingError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise SpendPacingError(f"{name} must be timezone-aware")
    return value


def _require_int(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpendPacingError(f"{name} must be an integer")
    if value < minimum:
        raise SpendPacingError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class DailyCap:
    """A spend cap that resets every local day in ``tz`` at ``day_start``.

    ``tolerance_bps`` is how far (in basis points of the expected pace) spend
    may run ahead of a linear pace before it is reported as ahead of pace.
    """

    limit: int
    tz: tzinfo
    day_start: time = time(0)
    tolerance_bps: int = 1_000

    def __post_init__(self) -> None:
        _require_int(self.limit, "limit", minimum=1)
        _require_int(self.tolerance_bps, "tolerance_bps", minimum=0)
        if not isinstance(self.tz, tzinfo):
            raise SpendPacingError("tz must be a tzinfo instance")
        if not isinstance(self.day_start, time):
            raise SpendPacingError("day_start must be a datetime.time")
        if self.day_start.tzinfo is not None:
            raise SpendPacingError("day_start must be a naive local time")


@dataclass(frozen=True)
class SpendEvent:
    """A single spend of ``amount`` minor units at the aware instant ``at``."""

    at: datetime
    amount: int

    def __post_init__(self) -> None:
        _require_aware(self.at, "at")
        _require_int(self.amount, "amount", minimum=0)


@dataclass(frozen=True)
class PacingReport:
    """Pacing state of one cap at one instant; datetimes are in UTC."""

    window_start: datetime
    window_end: datetime
    now: datetime
    limit: int
    spent: int
    expected: int
    remaining: int
    pace_allowance: int
    overspend: int
    status: str

    @property
    def elapsed_bps(self) -> int:
        """Elapsed share of the day window, in basis points (floored)."""
        total = _micros(self.window_end - self.window_start)
        return _micros(self.now - self.window_start) * _BPS // total


def _micros(delta: timedelta) -> int:
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _local_anchor(day: date, cap: DailyCap) -> datetime:
    """Return the UTC instant of ``cap.day_start`` on local date ``day``.

    A ``day_start`` that does not exist on ``day`` (a DST gap) resolves with
    the pre-transition offset, as :mod:`zoneinfo` does for ``fold=0``.
    """
    return datetime.combine(day, cap.day_start, tzinfo=cap.tz).astimezone(UTC)


def day_window(cap: DailyCap, now: datetime) -> tuple[datetime, datetime]:
    """Return the ``[start, end)`` UTC bounds of the cap day containing ``now``."""
    instant = _require_aware(now, "now").astimezone(UTC)
    anchor_date = instant.astimezone(cap.tz).date()
    if _local_anchor(anchor_date, cap) > instant:
        anchor_date -= timedelta(days=1)
    start = _local_anchor(anchor_date, cap)
    end = _local_anchor(anchor_date + timedelta(days=1), cap)
    return start, end


def evaluate_pacing(
    cap: DailyCap, events: Iterable[SpendEvent], now: datetime
) -> PacingReport:
    """Report spend, remaining capacity and pace status of ``cap`` at ``now``.

    Only events with ``window_start <= at <= now`` count; earlier days and
    future-dated events are ignored.
    """
    if not isinstance(cap, DailyCap):
        raise SpendPacingError("cap must be a DailyCap")
    start, end = day_window(cap, now)
    instant = now.astimezone(UTC)

    spent = 0
    for event in events:
        if not isinstance(event, SpendEvent):
            raise SpendPacingError("events must contain only SpendEvent items")
        if start <= event.at.astimezone(UTC) <= instant:
            spent += event.amount

    elapsed = _micros(instant - start)
    total = _micros(end - start)
    expected = cap.limit * elapsed // total
    pace_ceiling = min(cap.limit, expected * (_BPS + cap.tolerance_bps) // _BPS)

    if spent >= cap.limit:
        status = STATUS_EXHAUSTED
    elif spent > pace_ceiling:
        status = STATUS_AHEAD
    else:
        status = STATUS_ON_PACE

    return PacingReport(
        window_start=start,
        window_end=end,
        now=instant,
        limit=cap.limit,
        spent=spent,
        expected=expected,
        remaining=max(0, cap.limit - spent),
        pace_allowance=max(0, pace_ceiling - spent),
        overspend=max(0, spent - cap.limit),
        status=status,
    )


def can_spend(
    cap: DailyCap,
    events: Iterable[SpendEvent],
    now: datetime,
    amount: int,
    *,
    respect_pace: bool = True,
) -> bool:
    """Return whether spending ``amount`` at ``now`` stays within the cap.

    With ``respect_pace`` the amount must also fit the current pace allowance;
    otherwise only the remaining daily capacity is checked.
    """
    _require_int(amount, "amount", minimum=0)
    report = evaluate_pacing(cap, events, now)
    budget = report.pace_allowance if respect_pace else report.remaining
    return amount <= budget


def render_summary(report: PacingReport, label: str) -> str:
    """Render a short plain-text pacing summary for ``label``."""
    if not isinstance(label, str) or not label.strip():
        raise SpendPacingError("label must be a non-empty string")
    elapsed = report.elapsed_bps
    lines = [
        f"Spend pacing for {label.strip()}: {report.status}",
        f"Window: {report.window_start.isoformat()} to {report.window_end.isoformat()}"
        f" ({elapsed // 100}.{elapsed % 100:02d}% elapsed)",
        f"Spent {report.spent} of {report.limit} (expected {report.expected} by now)",
        f"Remaining today: {report.remaining}; spendable now at pace: "
        f"{report.pace_allowance}",
    ]
    if report.overspend:
        lines.append(f"Over cap by {report.overspend}")
    lines.append(f"-- {_SIGNATURE}")
    return "\n".join(lines)
