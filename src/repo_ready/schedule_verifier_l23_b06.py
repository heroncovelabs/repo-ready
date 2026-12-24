"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

Every job's fire times inside a UTC simulation window are expanded into
half-open ``[start, end)`` runs. The verifier then reports the concurrency
peak across all jobs, runs that overlap a maintenance window, and runs that
start too soon after the previous run of the same job.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .cron_parser_l23_b06 import CronExpression, iter_fire_times, parse_cron, to_utc

MAX_RUNS = 100_000


@dataclass(frozen=True)
class Job:
    name: str
    expression: str
    duration_minutes: int
    min_gap_minutes: int = 0
    cron: CronExpression = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.duration_minutes <= 0:
            raise ValueError(f"job {self.name!r}: duration_minutes must be positive")
        if self.min_gap_minutes < 0:
            raise ValueError(f"job {self.name!r}: min_gap_minutes must be non-negative")
        object.__setattr__(self, "cron", parse_cron(self.expression))


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ValueError(f"maintenance window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class JobRun:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    level: int
    start: datetime | None
    end: datetime | None
    jobs: tuple[str, ...]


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
    gap_minutes: float
    required_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[JobRun, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def concurrency_exceeded(self) -> bool:
        return self.max_concurrency is not None and self.peak.level > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)


def simulate_runs(jobs: Sequence[Job], window_start: datetime, window_end: datetime) -> list[JobRun]:
    """Expand every job's fire times in ``[window_start, window_end)`` into runs."""
    start, end = to_utc(window_start), to_utc(window_end)
    if end <= start:
        raise ValueError("simulation window end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    runs: list[JobRun] = []
    for job in jobs:
        duration = timedelta(minutes=job.duration_minutes)
        for fire in iter_fire_times(job.cron, start, inclusive=True):
            if fire >= end:
                break
            if len(runs) >= MAX_RUNS:
                raise ValueError(f"simulation exceeds {MAX_RUNS} runs; shorten the window")
            runs.append(JobRun(job.name, fire, fire + duration))
    runs.sort(key=lambda run: (run.start, run.job))
    return runs


def find_concurrency_peak(runs: Sequence[JobRun]) -> ConcurrencyPeak:
    """Return the first interval where the most runs overlap."""
    # Ends sort before starts at the same instant because runs are half-open.
    events = sorted(
        [(run.start, 1, run.job) for run in runs] + [(run.end, 0, run.job) for run in runs]
    )
    active: list[str] = []
    best = ConcurrencyPeak(0, None, None, ())
    for index, (moment, is_start, job) in enumerate(events):
        if is_start:
            active.append(job)
        else:
            active.remove(job)
        next_moment = events[index + 1][0] if index + 1 < len(events) else moment
        if len(active) > best.level and next_moment > moment:
            best = ConcurrencyPeak(len(active), moment, next_moment, tuple(sorted(active)))
    return best


def find_maintenance_collisions(
    runs: Sequence[JobRun], windows: Sequence[MaintenanceWindow]
) -> list[MaintenanceCollision]:
    return [
        MaintenanceCollision(run.job, window.name, run.start, run.end)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    ]


def find_gap_violations(runs: Sequence[JobRun], jobs: Sequence[Job]) -> list[GapViolation]:
    """Flag consecutive runs of one job separated by less than its ``min_gap_minutes``.

    A negative gap means the job overlaps its own previous run.
    """
    violations: list[GapViolation] = []
    for job in jobs:
        if job.min_gap_minutes == 0:
            continue
        own = [run for run in runs if run.job == job.name]
        for previous, current in zip(own, own[1:]):
            gap = (current.start - previous.end).total_seconds() / 60
            if gap < job.min_gap_minutes:
                violations.append(
                    GapViolation(job.name, previous.end, current.start, gap, job.min_gap_minutes)
                )
    violations.sort(key=lambda violation: (violation.next_start, violation.job))
    return violations


def verify_schedule(
    jobs: Sequence[Job],
    window_start: datetime,
    window_end: datetime,
    maintenance_windows: Sequence[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` over the window and report every detected conflict."""
    runs = simulate_runs(jobs, window_start, window_end)
    return ScheduleReport(
        runs=tuple(runs),
        peak=find_concurrency_peak(runs),
        collisions=tuple(find_maintenance_collisions(runs, maintenance_windows)),
        gap_violations=tuple(find_gap_violations(runs, jobs)),
        max_concurrency=max_concurrency,
    )
