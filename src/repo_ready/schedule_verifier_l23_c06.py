"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

``simulate_schedule(jobs, window_start, window_end, maintenance=(), min_gap=0)``
enumerates every fire time of each :class:`Job` inside the half-open window
``[window_start, window_end)`` and reports:

- ``peak_concurrency`` / ``peak_time``: the largest number of job runs
  overlapping at one instant, and the first instant it is reached.  A run
  occupies ``[start, start + duration)``; a run ending exactly when another
  starts does not overlap it.
- ``maintenance_collisions``: every run whose occupied interval overlaps a
  :class:`MaintenanceWindow` (same half-open rule).
- ``gap_violations``: every pair of consecutive starts of the same job whose
  gap is smaller than ``min_gap`` minutes.

All datetimes must be UTC (zero offset) or naive (treated as UTC).  Results
are deterministic: runs are ordered by start time, then job name.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_c06 import CronExpression, parse_cron

__all__ = [
    "Job",
    "MaintenanceWindow",
    "ScheduledRun",
    "Collision",
    "GapViolation",
    "ScheduleReport",
    "simulate_schedule",
]

# Upper bound on enumerated runs, so a pathological window cannot exhaust memory.
MAX_RUNS = 100_000


@dataclass(frozen=True)
class Job:
    """A cron-scheduled job; ``duration`` is in whole minutes (>= 1)."""

    name: str
    cron: str
    duration: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("job name must be a non-blank string")
        if not isinstance(self.cron, str):
            raise TypeError("job cron must be a string")
        if isinstance(self.duration, bool) or not isinstance(self.duration, int):
            raise TypeError("job duration must be an int")
        if self.duration < 1:
            raise ValueError("job duration must be at least 1 minute")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A named half-open maintenance interval ``[start, end)``."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("maintenance window name must be a non-blank string")
        start = _as_utc(self.start, "maintenance start")
        end = _as_utc(self.end, "maintenance end")
        if end <= start:
            raise ValueError("maintenance window end must be after its start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


@dataclass(frozen=True)
class ScheduledRun:
    """One simulated run: job ``name`` occupying ``[start, end)``."""

    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Collision:
    """A job run overlapping a maintenance window."""

    job: str
    run_start: datetime
    window: str


@dataclass(frozen=True)
class GapViolation:
    """Two consecutive starts of ``job`` closer together than ``min_gap``."""

    job: str
    first: datetime
    second: datetime
    gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    """Result of :func:`simulate_schedule`."""

    runs: tuple[ScheduledRun, ...]
    peak_concurrency: int
    peak_time: datetime | None
    maintenance_collisions: tuple[Collision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def has_conflicts(self) -> bool:
        """True when any maintenance collision or gap violation was found."""
        return bool(self.maintenance_collisions or self.gap_violations)


def _as_utc(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a datetime")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    offset = value.utcoffset()
    if offset is None or offset != timedelta(0):
        raise ValueError(f"{label} must be UTC (zero offset) or naive")
    return value.astimezone(timezone.utc)


def _occurrences(
    name: str, expression: CronExpression, start: datetime, end: datetime
) -> list[datetime]:
    """Return every matching minute in ``[start, end)`` (both UTC, minute-aligned)."""
    times: list[datetime] = []
    current = start
    while current < end:
        if expression.matches(current):
            times.append(current)
            if len(times) > MAX_RUNS:
                raise ValueError(f"job {name!r} exceeds {MAX_RUNS} runs in window")
        current += timedelta(minutes=1)
    return times


def _enumerate_runs(
    jobs: Sequence[Job], window_start: datetime, window_end: datetime
) -> list[ScheduledRun]:
    """Enumerate runs in order of start time, then job name."""
    runs: list[ScheduledRun] = []
    for job in jobs:
        expression = parse_cron(job.cron)
        for start in _occurrences(job.name, expression, window_start, window_end):
            runs.append(
                ScheduledRun(job.name, start, start + timedelta(minutes=job.duration))
            )
    runs.sort(key=lambda run: (run.start, run.name))
    return runs


def _peak(runs: Iterable[ScheduledRun]) -> tuple[int, datetime | None]:
    """Return ``(peak_concurrency, first_peak_time)`` for half-open runs.

    Ends are applied before starts at the same instant, so back-to-back
    runs do not count as overlapping.  The peak time is the first instant at
    which the maximum is reached.
    """
    events: list[tuple[datetime, int]] = []
    for run in runs:
        events.append((run.start, 1))
        events.append((run.end, -1))
    # Sorting on (time, delta) puts -1 (end) before +1 (start) at equal times.
    events.sort()
    active = 0
    peak = 0
    peak_time: datetime | None = None
    for moment, delta in events:
        active += delta
        if delta > 0 and active > peak:
            peak = active
            peak_time = moment
    return peak, peak_time


def _maintenance_collisions(
    runs: Iterable[ScheduledRun], windows: Sequence[MaintenanceWindow]
) -> tuple[Collision, ...]:
    """Return every run overlapping a window, in run order then window order."""
    collisions: list[Collision] = []
    for run in runs:
        for window in windows:
            if run.start < window.end and window.start < run.end:
                collisions.append(Collision(run.name, run.start, window.name))
    return tuple(collisions)


def _gap_violations(
    runs: Iterable[ScheduledRun], min_gap: int
) -> tuple[GapViolation, ...]:
    """Return consecutive same-job start pairs closer than ``min_gap`` minutes."""
    if min_gap <= 0:
        return ()
    by_job: dict[str, list[datetime]] = {}
    for run in runs:
        by_job.setdefault(run.name, []).append(run.start)
    violations: list[GapViolation] = []
    for name in sorted(by_job):
        starts = by_job[name]
        for first, second in zip(starts, starts[1:]):
            gap = int((second - first).total_seconds() // 60)
            if gap < min_gap:
                violations.append(GapViolation(name, first, second, gap))
    violations.sort(key=lambda item: (item.first, item.job))
    return tuple(violations)


def simulate_schedule(
    jobs: Iterable[Job],
    window_start: datetime,
    window_end: datetime,
    maintenance: Iterable[MaintenanceWindow] = (),
    min_gap: int = 0,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[window_start, window_end)`` and report conflicts.

    Seconds and microseconds in the window bounds are rounded up to the next
    whole minute, since cron fires on minute boundaries.  ``min_gap`` is in
    minutes; ``0`` disables gap checking.

    Raises:
        TypeError: wrongly typed arguments.
        ValueError: empty window, negative ``min_gap``, or too many runs.
    """
    job_list = list(jobs)
    for job in job_list:
        if not isinstance(job, Job):
            raise TypeError("jobs must contain Job instances")
    window_list = list(maintenance)
    for window in window_list:
        if not isinstance(window, MaintenanceWindow):
            raise TypeError("maintenance must contain MaintenanceWindow instances")
    if isinstance(min_gap, bool) or not isinstance(min_gap, int):
        raise TypeError("min_gap must be an int")
    if min_gap < 0:
        raise ValueError("min_gap must be non-negative")

    start = _as_utc(window_start, "window_start")
    end = _as_utc(window_end, "window_end")
    start = _ceil_to_minute(start)
    end = _ceil_to_minute(end)
    if end <= start:
        raise ValueError("window_end must be after window_start")

    runs = _enumerate_runs(job_list, start, end)
    peak, peak_time = _peak(runs)
    return ScheduleReport(
        runs=tuple(runs),
        peak_concurrency=peak,
        peak_time=peak_time,
        maintenance_collisions=_maintenance_collisions(runs, window_list),
        gap_violations=_gap_violations(runs, min_gap),
    )


def _ceil_to_minute(moment: datetime) -> datetime:
    """Round ``moment`` up to the next whole minute (no-op when already aligned)."""
    if moment.second == 0 and moment.microsecond == 0:
        return moment
    floored = moment.replace(second=0, microsecond=0)
    return floored + timedelta(minutes=1)
