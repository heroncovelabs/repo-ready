"""Simulate cron jobs over a UTC horizon and verify the resulting schedule.

Pure standard library.  :func:`simulate_schedule` expands every job's cron
schedule into runs inside ``[start, end)``; each run occupies the half-open
interval ``[fire_time, fire_time + duration)``.  The report lists:

* the concurrency peak: the largest number of simultaneously active runs,
  the first moment it is reached and which jobs are running then;
* maintenance-window collisions: runs whose interval intersects a window;
* minimum-gap violations: consecutive runs of the same job whose idle time
  (next start minus previous end) is shorter than the job's ``min_gap``.
  A negative gap means the job overlaps itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import takewhile

from .cron_parser_l23_b06 import CronExpression, iter_fire_times, parse_cron, to_utc

__all__ = [
    "ConcurrencyPeak",
    "GapViolation",
    "Job",
    "MaintenanceCollision",
    "MaintenanceWindow",
    "Run",
    "SimulationReport",
    "simulate_schedule",
]


@dataclass(frozen=True)
class Job:
    name: str
    schedule: str | CronExpression
    duration: timedelta
    min_gap: timedelta | None = None


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Run:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    count: int
    at: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: Run
    window: MaintenanceWindow


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: Run
    following: Run
    gap: timedelta
    required: timedelta


@dataclass(frozen=True)
class SimulationReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def exceeds_concurrency(self) -> bool:
        return self.max_concurrency is not None and self.peak.count > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.exceeds_concurrency)


def simulate_schedule(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Expand ``jobs`` over ``[start, end)`` and verify the schedule."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    windows = tuple(
        MaintenanceWindow(window.name, to_utc(window.start), to_utc(window.end))
        for window in windows
    )
    for window in windows:
        if window.end <= window.start:
            raise ValueError(f"maintenance window {window.name!r} must end after it starts")

    runs_by_job = {job.name: _expand(job, start, end) for job in jobs}
    runs = tuple(sorted((run for runs in runs_by_job.values() for run in runs),
                        key=lambda run: (run.start, run.job)))
    collisions = tuple(
        MaintenanceCollision(run, window)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    )
    gap_violations = tuple(
        violation for job in jobs for violation in _gap_violations(job, runs_by_job[job.name])
    )
    return SimulationReport(
        runs=runs,
        peak=_concurrency_peak(runs),
        collisions=collisions,
        gap_violations=gap_violations,
        max_concurrency=max_concurrency,
    )


def _expand(job: Job, start: datetime, end: datetime) -> list[Run]:
    if job.duration <= timedelta(0):
        raise ValueError(f"job {job.name!r} must have a positive duration")
    cron = parse_cron(job.schedule) if isinstance(job.schedule, str) else job.schedule
    fire_times = takewhile(lambda moment: moment < end, iter_fire_times(cron, start, inclusive=True))
    return [Run(job.name, moment, moment + job.duration) for moment in fire_times]


def _gap_violations(job: Job, runs: list[Run]) -> list[GapViolation]:
    if job.min_gap is None:
        return []
    violations = []
    for previous, following in zip(runs, runs[1:]):
        gap = following.start - previous.end
        if gap < job.min_gap:
            violations.append(GapViolation(job.name, previous, following, gap, job.min_gap))
    return violations


def _concurrency_peak(runs: Sequence[Run]) -> ConcurrencyPeak:
    # Intervals are half-open, so at equal times ends (0) sort before starts (1).
    events = sorted(
        [(run.end, 0, index) for index, run in enumerate(runs)]
        + [(run.start, 1, index) for index, run in enumerate(runs)]
    )
    active: set[int] = set()
    peak = ConcurrencyPeak(count=0, at=None, jobs=())
    for moment, is_start, index in events:
        if not is_start:
            active.discard(index)
            continue
        active.add(index)
        if len(active) > peak.count:
            jobs = tuple(sorted(runs[i].job for i in active))
            peak = ConcurrencyPeak(count=len(active), at=moment, jobs=jobs)
    return peak
