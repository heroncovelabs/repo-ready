"""Simulate overlapping cron jobs and verify maintenance-window conflicts.

``simulate_schedule(jobs, start, end, ...)`` expands every job's cron
expression over the half-open window ``[start, end)`` (UTC).  Each fire time
starts a run that lasts ``duration_minutes``, occupying ``[t, t + duration)``.
The simulator reports:

- the concurrency peak: the largest number of runs active at one instant,
  the first instant it is reached and the jobs running then;
- maintenance-window collisions: runs whose interval overlaps a maintenance
  window ``[window_start, window_end)``;
- minimum-gap violations: for one job, consecutive runs whose idle time
  (next start minus previous end) is smaller than ``min_gap_minutes``.
  Overlapping runs of the same job therefore always violate a positive gap.

Run start times are inclusive of ``start`` and exclusive of ``end``.  A run
that starts inside the window but ends after it is still simulated in full.

Errors are ``TypeError`` for wrongly typed inputs and ``ValueError`` for
blank names, non-positive durations, reversed or empty windows, negative
gaps, and naive or non-UTC datetimes.  Malformed cron expressions raise
:class:`repo_ready.cron_parser_l23_a06.CronParseError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_a06 import (
    ensure_utc,
    fire_times_between,
    parse_cron,
)

__all__ = [
    "ConcurrencyPeak",
    "GapViolation",
    "Job",
    "JobRun",
    "MaintenanceCollision",
    "MaintenanceWindow",
    "ScheduleReport",
    "simulate_schedule",
]


@dataclass(frozen=True)
class Job:
    """A recurring job: a name, a 5-field cron expression and a run length."""

    name: str
    expression: str
    duration_minutes: int = 1


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval ``[start, end)`` during which jobs must not run."""

    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class JobRun:
    """One simulated run of a job occupying ``[start, end)``."""

    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    """The highest number of simultaneously active runs.

    ``jobs`` are the sorted names of the jobs running at ``time``, the first
    instant at which ``concurrent`` is reached.  ``concurrent`` is 0 when no
    runs are simulated.
    """

    concurrent: int
    time: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    """A run whose interval overlaps a maintenance window."""

    window: str
    job: str
    run_start: datetime
    run_end: datetime


@dataclass(frozen=True)
class GapViolation:
    """Two consecutive runs of one job separated by less than the minimum gap."""

    job: str
    previous_start: datetime
    next_start: datetime
    gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    """Result of :func:`simulate_schedule`."""

    runs: tuple[JobRun, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def ok(self) -> bool:
        """True when there are no maintenance collisions and no gap violations."""
        return not self.collisions and not self.gap_violations


def _validate_name(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value.strip():
        raise ValueError(f"{label} must not be blank")
    return value


def _validate_jobs(jobs: object) -> tuple[Job, ...]:
    if isinstance(jobs, (str, bytes)) or not isinstance(jobs, Iterable):
        raise TypeError("jobs must be an iterable of Job")
    checked: list[Job] = []
    for job in jobs:
        if not isinstance(job, Job):
            raise TypeError("every job must be a Job")
        _validate_name(job.name, "job name")
        if not isinstance(job.expression, str):
            raise TypeError("job expression must be a string")
        if isinstance(job.duration_minutes, bool) or not isinstance(
            job.duration_minutes, int
        ):
            raise TypeError("duration_minutes must be an int")
        if job.duration_minutes < 1:
            raise ValueError(f"duration_minutes of job {job.name!r} must be at least 1")
        parse_cron(job.expression)  # raises CronParseError on malformed input
        checked.append(job)
    names = [job.name for job in checked]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    return tuple(checked)


def _validate_windows(windows: object) -> tuple[MaintenanceWindow, ...]:
    if isinstance(windows, (str, bytes)) or not isinstance(windows, Iterable):
        raise TypeError("windows must be an iterable of MaintenanceWindow")
    checked: list[MaintenanceWindow] = []
    for window in windows:
        if not isinstance(window, MaintenanceWindow):
            raise TypeError("every window must be a MaintenanceWindow")
        _validate_name(window.name, "window name")
        start = ensure_utc(window.start)
        end = ensure_utc(window.end)
        if end <= start:
            raise ValueError(f"window {window.name!r} must end after it starts")
        checked.append(MaintenanceWindow(window.name, start, end))
    return tuple(checked)


def _peak(runs: tuple[JobRun, ...]) -> ConcurrencyPeak:
    """Sweep run boundaries; ends at an instant are applied before starts."""
    if not runs:
        return ConcurrencyPeak(concurrent=0, time=None, jobs=())
    events: list[tuple[datetime, int, str]] = []
    for run in runs:
        events.append((run.start, 1, run.job))
        events.append((run.end, -1, run.job))
    events.sort(key=lambda event: (event[0], event[1]))

    active: dict[str, int] = {}
    best = ConcurrencyPeak(concurrent=0, time=None, jobs=())
    total = 0
    index = 0
    while index < len(events):
        instant = events[index][0]
        # apply every boundary at this instant: ends (-1) before starts (+1)
        while index < len(events) and events[index][0] == instant:
            _, delta, job = events[index]
            active[job] = active.get(job, 0) + delta
            if active[job] == 0:
                del active[job]
            total += delta
            index += 1
        if total > best.concurrent:
            jobs = tuple(sorted(active))
            best = ConcurrencyPeak(concurrent=total, time=instant, jobs=jobs)
    return best


def _gap_violations(
    runs: tuple[JobRun, ...], min_gap_minutes: int
) -> tuple[GapViolation, ...]:
    violations: list[GapViolation] = []
    by_job: dict[str, list[JobRun]] = {}
    for run in runs:
        by_job.setdefault(run.job, []).append(run)
    for job_runs in by_job.values():
        for previous, following in zip(job_runs, job_runs[1:]):
            gap = int((following.start - previous.end).total_seconds() // 60)
            if gap < min_gap_minutes:
                violations.append(
                    GapViolation(
                        job=previous.job,
                        previous_start=previous.start,
                        next_start=following.start,
                        gap_minutes=gap,
                    )
                )
    violations.sort(key=lambda v: (v.previous_start, v.job))
    return tuple(violations)


def simulate_schedule(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    windows: Iterable[MaintenanceWindow] = (),
    min_gap_minutes: int = 0,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify the schedule.

    Runs are ordered by start time, then job name.  Collisions are ordered
    by run start, then window name, then job name.

    Raises:
        TypeError: for wrongly typed arguments.
        ValueError: for blank or duplicate job names, non-positive durations,
            an empty or reversed simulation window, a reversed or empty
            maintenance window, a negative ``min_gap_minutes``, or a naive
            or non-UTC datetime.
        CronParseError: for a malformed cron expression.
    """
    checked_jobs = _validate_jobs(jobs)
    checked_windows = _validate_windows(windows)
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, int):
        raise TypeError("min_gap_minutes must be an int")
    if min_gap_minutes < 0:
        raise ValueError("min_gap_minutes must not be negative")
    lower = ensure_utc(start)
    upper = ensure_utc(end)
    if upper <= lower:
        raise ValueError("end must be later than start")

    runs: list[JobRun] = []
    for job in checked_jobs:
        schedule = parse_cron(job.expression)
        span = timedelta(minutes=job.duration_minutes)
        for fire in fire_times_between(schedule, lower, upper):
            runs.append(JobRun(job=job.name, start=fire, end=fire + span))
    runs.sort(key=lambda run: (run.start, run.job))
    ordered = tuple(runs)

    collisions: list[MaintenanceCollision] = []
    for window in checked_windows:
        for run in ordered:
            if run.start < window.end and window.start < run.end:
                collisions.append(
                    MaintenanceCollision(
                        window=window.name,
                        job=run.job,
                        run_start=run.start,
                        run_end=run.end,
                    )
                )
    collisions.sort(key=lambda c: (c.run_start, c.window, c.job))

    return ScheduleReport(
        runs=ordered,
        peak=_peak(ordered),
        collisions=tuple(collisions),
        gap_violations=_gap_violations(ordered, min_gap_minutes),
    )
