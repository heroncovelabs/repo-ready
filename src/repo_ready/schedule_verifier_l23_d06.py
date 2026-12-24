"""Multi-job cron schedule simulator and conflict verifier.

``simulate`` expands every job's cron expression into runs that start within
``[start, end)`` and reports:

- the concurrency peak: the largest number of runs active at once, when it
  first occurs, and which jobs are running then;
- maintenance-window collisions: runs whose ``[start, start + duration)``
  interval overlaps a window's ``[start, end)``;
- minimum-gap violations: consecutive runs of the same job where the idle
  time between one run's end and the next run's start is below the job's
  ``min_gap`` (a negative gap means the job overlaps itself).

All times are UTC; naive datetimes are interpreted as UTC. Results are
deterministic and ordered by time, then job name.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import takewhile

from .cron_parser_l23_d06 import CronExpression, iter_fire_times, parse_cron

__all__ = [
    "ConcurrencyPeak",
    "GapViolation",
    "Job",
    "MaintenanceCollision",
    "MaintenanceWindow",
    "Run",
    "SimulationReport",
    "simulate",
]


def _to_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


@dataclass(frozen=True)
class Job:
    """A named cron job with a fixed run duration and optional minimum gap."""

    name: str
    expression: str
    duration: timedelta
    min_gap: timedelta | None = None

    def __post_init__(self) -> None:
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open ``[start, end)`` interval during which no job may run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _to_utc(self.start))
        object.__setattr__(self, "end", _to_utc(self.end))
        if self.end <= self.start:
            raise ValueError(f"window {self.name!r}: end must be after start")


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
    job: str
    window: str
    run_start: datetime
    run_end: datetime


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_start: datetime
    start: datetime
    gap: timedelta
    min_gap: timedelta


@dataclass(frozen=True)
class SimulationReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def concurrency_exceeded(self) -> bool:
        return self.max_concurrency is not None and self.peak.count > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)


def _expand_runs(job: Job, cron: CronExpression, start: datetime, end: datetime) -> list[Run]:
    fire_times = iter_fire_times(cron, start - timedelta(minutes=1))
    return [
        Run(job.name, moment, moment + job.duration)
        for moment in takewhile(lambda moment: moment < end, fire_times)
    ]


def _concurrency_peak(runs: list[Run]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant: half-open intervals touching
    # end-to-start do not overlap.
    events = sorted(
        [(run.end, 0, run.job) for run in runs] + [(run.start, 1, run.job) for run in runs]
    )
    active: Counter[str] = Counter()
    peak = ConcurrencyPeak(0, None, ())
    for moment, is_start, job in events:
        if is_start:
            active[job] += 1
            if active.total() > peak.count:
                peak = ConcurrencyPeak(active.total(), moment, tuple(sorted(active.elements())))
        else:
            active[job] -= 1
    return peak


def _collisions(runs: list[Run], windows: tuple[MaintenanceWindow, ...]) -> list[MaintenanceCollision]:
    return [
        MaintenanceCollision(run.job, window.name, run.start, run.end)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    ]


def _gap_violations(job: Job, runs: list[Run]) -> list[GapViolation]:
    if job.min_gap is None:
        return []
    return [
        GapViolation(job.name, previous.start, current.start, current.start - previous.end, job.min_gap)
        for previous, current in zip(runs, runs[1:])
        if current.start - previous.end < job.min_gap
    ]


def simulate(
    jobs: list[Job] | tuple[Job, ...],
    start: datetime,
    end: datetime,
    *,
    windows: list[MaintenanceWindow] | tuple[MaintenanceWindow, ...] = (),
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` for runs starting in ``[start, end)`` and verify them."""
    start, end = _to_utc(start), _to_utc(end)
    if end <= start:
        raise ValueError("end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs: list[Run] = []
    gap_violations: list[GapViolation] = []
    for job in jobs:
        job_runs = _expand_runs(job, parse_cron(job.expression), start, end)
        runs.extend(job_runs)
        gap_violations.extend(_gap_violations(job, job_runs))

    runs.sort(key=lambda run: (run.start, run.job))
    gap_violations.sort(key=lambda violation: (violation.start, violation.job))
    return SimulationReport(
        runs=tuple(runs),
        peak=_concurrency_peak(runs),
        collisions=tuple(_collisions(runs, tuple(windows))),
        gap_violations=tuple(gap_violations),
        max_concurrency=max_concurrency,
    )
