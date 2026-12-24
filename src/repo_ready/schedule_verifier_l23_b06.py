"""Simulate overlapping cron jobs and verify them against maintenance windows.

Pure standard library.  Jobs are :class:`ScheduledJob` values holding a 5-field
cron expression (see :mod:`repo_ready.cron_parser_l23_b06`) and a run duration
in minutes.  :func:`simulate_runs` expands every job into concrete
:class:`JobRun` intervals that start inside a half-open window
``[window_start, window_end)``.  Intervals are half-open ``[start, end)``.

The checks are:

- :func:`peak_concurrency`: the largest number of runs active at one instant,
  with the first instant at which that peak is reached;
- :func:`find_maintenance_collisions`: runs overlapping a maintenance window;
- :func:`find_min_gap_violations`: consecutive runs of the same job that start
  less than ``min_gap_minutes`` after the previous run of that job ended.

:func:`verify_schedule` runs all three and returns a :class:`VerificationReport`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import next_fire_times, parse_cron

__all__ = [
    "ScheduledJob",
    "MaintenanceWindow",
    "JobRun",
    "Collision",
    "GapViolation",
    "Peak",
    "VerificationReport",
    "simulate_runs",
    "peak_concurrency",
    "find_maintenance_collisions",
    "find_min_gap_violations",
    "verify_schedule",
]

UTC = timezone.utc


def _to_utc(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _check_name(name: object, label: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return name


@dataclass(frozen=True)
class ScheduledJob:
    """A recurring job: ``name``, cron ``expression`` and ``duration_minutes``."""

    name: str
    expression: str
    duration_minutes: int

    def __post_init__(self) -> None:
        _check_name(self.name, "job name")
        parse_cron(self.expression)
        if isinstance(self.duration_minutes, bool) or not isinstance(self.duration_minutes, int):
            raise TypeError("duration_minutes must be an int")
        if self.duration_minutes < 1:
            raise ValueError("duration_minutes must be at least 1")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open maintenance interval ``[start, end)`` with a ``name``."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _check_name(self.name, "window name")
        start = _to_utc(self.start, "window start")
        end = _to_utc(self.end, "window end")
        if end <= start:
            raise ValueError("maintenance window end must be after its start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


@dataclass(frozen=True)
class JobRun:
    """One concrete execution of a job over ``[start, end)``."""

    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Collision:
    """A job run overlapping a maintenance window."""

    job: str
    window: str
    run_start: datetime
    run_end: datetime


@dataclass(frozen=True)
class GapViolation:
    """Two consecutive runs of ``job`` with less than the required gap."""

    job: str
    previous_end: datetime
    next_start: datetime
    gap_minutes: int


@dataclass(frozen=True)
class Peak:
    """Maximum concurrency and the first instant it is reached."""

    count: int
    at: datetime | None
    jobs: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class VerificationReport:
    """Aggregated result of :func:`verify_schedule`."""

    runs: tuple[JobRun, ...]
    peak: Peak
    collisions: tuple[Collision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def ok(self) -> bool:
        """True when there are no collisions and no gap violations."""
        return not self.collisions and not self.gap_violations


def simulate_runs(
    jobs: Iterable[ScheduledJob], window_start: datetime, window_end: datetime
) -> list[JobRun]:
    """Expand jobs into runs whose start lies in ``[window_start, window_end)``.

    Runs are sorted by start time, then job name.

    Raises:
        TypeError: for non-datetime bounds or non-ScheduledJob entries.
        ValueError: if ``window_end`` is not after ``window_start``.
    """
    start = _to_utc(window_start, "window_start")
    end = _to_utc(window_end, "window_end")
    if end <= start:
        raise ValueError("window_end must be after window_start")
    runs: list[JobRun] = []
    for job in jobs:
        if not isinstance(job, ScheduledJob):
            raise TypeError("jobs must contain ScheduledJob values")
        spec = parse_cron(job.expression)
        duration = timedelta(minutes=job.duration_minutes)
        cursor = start - timedelta(minutes=1)
        while True:
            fire = next_fire_times(spec, cursor, 1)
            if not fire or fire[0] >= end:
                break
            runs.append(JobRun(job.name, fire[0], fire[0] + duration))
            cursor = fire[0]
    runs.sort(key=lambda r: (r.start, r.job))
    return runs


def peak_concurrency(runs: Sequence[JobRun]) -> Peak:
    """Return the maximum number of simultaneously active runs.

    Intervals are half-open, so a run ending at ``t`` does not overlap one
    starting at ``t``.  ``at`` is the earliest start at which the peak occurs,
    ``jobs`` the sorted names of the runs active then (one entry per run).  An empty input gives
    ``Peak(0, None, ())``.
    """
    events: list[tuple[datetime, int, str]] = []
    for run in runs:
        events.append((run.start, 1, run.job))
        events.append((run.end, -1, run.job))
    # Ends (-1) sort before starts (+1) at the same instant.
    events.sort(key=lambda e: (e[0], e[1]))
    active: dict[str, int] = {}
    best = Peak(0, None, ())
    current = 0
    for instant, delta, job in events:
        if delta == 1:
            active[job] = active.get(job, 0) + 1
            current += 1
            if current > best.count:
                best = Peak(
                    current,
                    instant,
                    tuple(sorted(j for j, n in active.items() for _ in range(n))),
                )
        else:
            active[job] -= 1
            current -= 1
    return best


def find_maintenance_collisions(
    runs: Iterable[JobRun], windows: Iterable[MaintenanceWindow]
) -> list[Collision]:
    """Return every run that overlaps a maintenance window (half-open)."""
    window_list = list(windows)
    collisions: list[Collision] = []
    for run in runs:
        for window in window_list:
            if run.start < window.end and window.start < run.end:
                collisions.append(Collision(run.job, window.name, run.start, run.end))
    collisions.sort(key=lambda c: (c.run_start, c.job, c.window))
    return collisions


def find_min_gap_violations(runs: Iterable[JobRun], min_gap_minutes: int) -> list[GapViolation]:
    """Report same-job consecutive runs separated by less than ``min_gap_minutes``.

    The gap is the time from the previous run's end to the next run's start.
    ``min_gap_minutes`` must be a non-negative int.  A negative gap (the next
    run starts before the previous one ended) is always a violation, so
    overlapping runs of one job are reported even when ``min_gap_minutes`` is 0.
    """
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, int):
        raise TypeError("min_gap_minutes must be an int")
    if min_gap_minutes < 0:
        raise ValueError("min_gap_minutes must not be negative")
    by_job: dict[str, list[JobRun]] = {}
    for run in runs:
        by_job.setdefault(run.job, []).append(run)
    violations: list[GapViolation] = []
    for job, job_runs in by_job.items():
        ordered = sorted(job_runs, key=lambda r: r.start)
        for prev, nxt in zip(ordered, ordered[1:]):
            gap = int((nxt.start - prev.end).total_seconds() // 60)
            if gap < min_gap_minutes:
                violations.append(GapViolation(job, prev.end, nxt.start, gap))
    violations.sort(key=lambda v: (v.next_start, v.job))
    return violations


def verify_schedule(
    jobs: Iterable[ScheduledJob],
    windows: Iterable[MaintenanceWindow],
    window_start: datetime,
    window_end: datetime,
    min_gap_minutes: int = 0,
) -> VerificationReport:
    """Simulate the jobs over ``[window_start, window_end)`` and run all checks."""
    job_list = list(jobs)
    runs = simulate_runs(job_list, window_start, window_end)
    return VerificationReport(
        runs=tuple(runs),
        peak=peak_concurrency(runs),
        collisions=tuple(find_maintenance_collisions(runs, windows)),
        gap_violations=tuple(find_min_gap_violations(runs, min_gap_minutes)),
    )
