"""Simulate several cron jobs over a UTC horizon and verify their schedule.

Every job fires according to its cron expression and then runs for a fixed
duration, occupying the half-open interval ``[start, start + duration)``.
:func:`simulate` expands all runs that start inside the horizon and reports:

* the concurrency peak: the highest number of simultaneously active runs and
  every interval during which that peak holds;
* maintenance-window collisions: runs overlapping any maintenance window;
* minimum-gap violations: consecutive runs of the same job whose idle time
  (next start minus previous end) is shorter than the job's ``min_gap``.

Results are fully deterministic: runs are ordered by start time then job name.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_c06 import (
    CronExpression,
    iter_fire_times,
    parse_cron,
    to_utc,
)


@dataclass(frozen=True)
class Job:
    name: str
    schedule: str
    duration: timedelta
    min_gap: timedelta = timedelta(0)
    expression: CronExpression = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")
        if self.min_gap < timedelta(0):
            raise ValueError(f"job {self.name!r}: min_gap must not be negative")
        object.__setattr__(self, "expression", parse_cron(self.schedule))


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
class Run:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    start: datetime
    end: datetime
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class WindowCollision:
    run: Run
    window: str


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
    peak_concurrency: int
    peaks: tuple[ConcurrencyPeak, ...]
    collisions: tuple[WindowCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def concurrency_exceeded(self) -> bool:
        return self.max_concurrency is not None and self.peak_concurrency > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)


def _expand_runs(job: Job, start: datetime, end: datetime) -> list[Run]:
    runs = []
    for fire in iter_fire_times(job.expression, start - timedelta(minutes=1)):
        if fire >= end:
            break
        if fire >= start:
            runs.append(Run(job.name, fire, fire + job.duration))
    return runs


def _find_peaks(runs: list[Run]) -> tuple[int, tuple[ConcurrencyPeak, ...]]:
    # Ends sort before starts at the same instant because intervals are half-open.
    events = sorted(
        [(run.end, 0, run) for run in runs] + [(run.start, 1, run) for run in runs],
        key=lambda event: (event[0], event[1], event[2].job),
    )
    active: list[Run] = []
    peak = 0
    peaks: list[ConcurrencyPeak] = []
    for index, (moment, kind, run) in enumerate(events):
        if kind == 0:
            active.remove(run)
        else:
            active.append(run)
        next_moment = events[index + 1][0] if index + 1 < len(events) else moment
        if next_moment == moment or len(active) < peak or not active:
            continue
        if len(active) > peak:
            peak = len(active)
            peaks = []
        segment = ConcurrencyPeak(moment, next_moment, tuple(sorted(r.job for r in active)))
        if peaks and peaks[-1].end == segment.start and peaks[-1].jobs == segment.jobs:
            segment = ConcurrencyPeak(peaks.pop().start, segment.end, segment.jobs)
        peaks.append(segment)
    return peak, tuple(peaks)


def _find_gap_violations(job: Job, runs: list[Run]) -> list[GapViolation]:
    violations = []
    for previous, following in zip(runs, runs[1:]):
        gap = following.start - previous.end
        if gap < job.min_gap:
            violations.append(GapViolation(job.name, previous, following, gap, job.min_gap))
    return violations


def simulate(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    windows: Sequence[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` for runs starting in ``[start, end)`` and verify them."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs: list[Run] = []
    gap_violations: list[GapViolation] = []
    for job in jobs:
        job_runs = _expand_runs(job, start, end)
        runs.extend(job_runs)
        gap_violations.extend(_find_gap_violations(job, job_runs))
    runs.sort(key=lambda run: (run.start, run.job))
    gap_violations.sort(key=lambda v: (v.following.start, v.job))

    collisions = [
        WindowCollision(run, window.name)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    ]
    peak, peaks = _find_peaks(runs)
    return SimulationReport(
        runs=tuple(runs),
        peak_concurrency=peak,
        peaks=peaks,
        collisions=tuple(collisions),
        gap_violations=tuple(gap_violations),
        max_concurrency=max_concurrency,
    )
