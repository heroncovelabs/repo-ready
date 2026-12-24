"""Multi-job cron schedule simulator and conflict verifier.

``simulate_schedule`` expands every ``ScheduledJob`` into concrete runs
whose start falls inside the half-open UTC horizon ``[start, end)``. Each
run occupies ``[fire_time, fire_time + duration)``. The resulting report
lists:

- the concurrency peak: the highest number of simultaneously active runs and
  every interval in which that peak is reached;
- concurrency violations: intervals with more active runs than
  ``max_concurrency`` (when a limit is given);
- maintenance collisions: runs that overlap a ``MaintenanceWindow``;
- gap violations: consecutive runs of one job that start less than the job's
  ``min_gap`` after the previous run ended (overlapping runs of the same job
  produce a negative gap).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_d06 import CronExpression, as_utc, iter_fire_times, parse_cron


@dataclass(frozen=True)
class ScheduledJob:
    name: str
    cron: str | CronExpression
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
class ConcurrencyInterval:
    start: datetime
    end: datetime
    jobs: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.jobs)


@dataclass(frozen=True)
class MaintenanceCollision:
    job: str
    window: str
    run_start: datetime
    run_end: datetime


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_end: datetime
    next_start: datetime
    gap: timedelta
    required: timedelta


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak_concurrency: int
    peak_intervals: tuple[ConcurrencyInterval, ...]
    concurrency_violations: tuple[ConcurrencyInterval, ...]
    maintenance_collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def ok(self) -> bool:
        return not (
            self.concurrency_violations or self.maintenance_collisions or self.gap_violations
        )


def _expand_runs(job: ScheduledJob, start: datetime, end: datetime) -> list[Run]:
    expr = job.cron if isinstance(job.cron, CronExpression) else parse_cron(job.cron)
    runs = []
    for fire in iter_fire_times(expr, start, inclusive=True):
        if fire >= end:
            break
        runs.append(Run(job.name, fire, fire + job.duration))
    return runs


def _concurrency_intervals(runs: list[Run]) -> list[ConcurrencyInterval]:
    """Sweep the runs and return every maximal interval with constant activity."""
    events: list[tuple[datetime, int, int]] = []
    for index, run in enumerate(runs):
        events.append((run.start, 1, index))
        events.append((run.end, 0, index))
    # Ends sort before starts at the same instant: runs are half-open.
    events.sort()

    intervals: list[ConcurrencyInterval] = []
    active: set[int] = set()
    position = 0
    while position < len(events):
        moment = events[position][0]
        while position < len(events) and events[position][0] == moment:
            _, is_start, index = events[position]
            if is_start:
                active.add(index)
            else:
                active.discard(index)
            position += 1
        if active and position < len(events):
            jobs = tuple(sorted(runs[index].job for index in active))
            intervals.append(ConcurrencyInterval(moment, events[position][0], jobs))
    return intervals


def _maintenance_collisions(
    runs: list[Run], windows: list[MaintenanceWindow]
) -> list[MaintenanceCollision]:
    return [
        MaintenanceCollision(run.job, window.name, run.start, run.end)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    ]


def _gap_violations(job: ScheduledJob, runs: list[Run]) -> list[GapViolation]:
    if job.min_gap is None:
        return []
    return [
        GapViolation(job.name, previous.end, current.start, current.start - previous.end, job.min_gap)
        for previous, current in zip(runs, runs[1:])
        if current.start - previous.end < job.min_gap
    ]


def simulate_schedule(
    jobs: Sequence[ScheduledJob],
    start: datetime,
    end: datetime,
    *,
    maintenance_windows: Sequence[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and report conflicts."""
    start, end = as_utc(start), as_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    for job in jobs:
        if job.duration <= timedelta(0):
            raise ValueError(f"job {job.name!r} must have a positive duration")
    windows = [
        MaintenanceWindow(window.name, as_utc(window.start), as_utc(window.end))
        for window in maintenance_windows
    ]
    for window in windows:
        if window.end <= window.start:
            raise ValueError(f"maintenance window {window.name!r} must end after it starts")

    runs: list[Run] = []
    gap_violations: list[GapViolation] = []
    for job in jobs:
        job_runs = _expand_runs(job, start, end)
        runs.extend(job_runs)
        gap_violations.extend(_gap_violations(job, job_runs))
    runs.sort(key=lambda run: (run.start, run.job))

    intervals = _concurrency_intervals(runs)
    peak = max((interval.count for interval in intervals), default=0)
    return ScheduleReport(
        runs=tuple(runs),
        peak_concurrency=peak,
        peak_intervals=tuple(interval for interval in intervals if interval.count == peak),
        concurrency_violations=tuple(
            interval
            for interval in intervals
            if max_concurrency is not None and interval.count > max_concurrency
        ),
        maintenance_collisions=tuple(_maintenance_collisions(runs, windows)),
        gap_violations=tuple(gap_violations),
    )
