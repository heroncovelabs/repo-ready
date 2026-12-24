"""Multi-job cron schedule simulator and conflict verifier.

``simulate`` expands every job's cron expression over a UTC horizon
``[start, end)`` into runs lasting the job's duration, then reports:

* the concurrency peak: the largest number of simultaneously active runs,
  the first instant it is reached and the jobs active at that instant;
* maintenance collisions: runs overlapping a maintenance window;
* minimum-gap violations: consecutive runs of the same job separated by
  less than ``min_gap`` idle time (a negative gap means the runs overlap).

Runs and windows are half-open intervals, so a run ending exactly when
another run or a window starts does not conflict with it.  Only runs that
start inside the horizon are simulated.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise, takewhile

from .cron_parser_l23_c06 import CronExpression, parse_cron, to_utc


@dataclass(frozen=True)
class Job:
    name: str
    expression: CronExpression
    duration: timedelta

    def __post_init__(self) -> None:
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r} duration must be positive")

    @classmethod
    def parse(cls, name: str, cron: str, duration: timedelta) -> Job:
        return cls(name, parse_cron(cron), duration)


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ValueError(f"window {self.name!r} must end after it starts")


@dataclass(frozen=True)
class Run:
    job: str
    start: datetime
    end: datetime

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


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


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def has_conflicts(self) -> bool:
        return bool(self.collisions or self.gap_violations)


def simulate(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    windows: Iterable[MaintenanceWindow] = (),
    min_gap: timedelta = timedelta(0),
) -> ScheduleReport:
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs = tuple(
        sorted(
            (run for job in jobs for run in _expand(job, start, end)),
            key=lambda run: (run.start, run.job),
        )
    )
    windows = sorted(windows, key=lambda window: (window.start, window.name))
    collisions = tuple(
        MaintenanceCollision(run, window)
        for run in runs
        for window in windows
        if run.overlaps(window.start, window.end)
    )
    return ScheduleReport(
        runs=runs,
        peak=_concurrency_peak(runs),
        collisions=collisions,
        gap_violations=_gap_violations(runs, min_gap),
    )


def _expand(job: Job, start: datetime, end: datetime) -> list[Run]:
    fires = job.expression.iter_fire_times(start - timedelta(minutes=1))
    return [
        Run(job.name, fire, fire + job.duration)
        for fire in takewhile(lambda fire: fire < end, fires)
        if fire >= start
    ]


def _concurrency_peak(runs: Sequence[Run]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant (half-open intervals).
    events = sorted(
        [(run.start, 1, run) for run in runs]
        + [(run.end, -1, run) for run in runs],
        key=lambda event: (event[0], event[1], event[2].job),
    )
    active: list[Run] = []
    peak = ConcurrencyPeak(0, None, ())
    for moment, delta, run in events:
        if delta < 0:
            active.remove(run)
            continue
        active.append(run)
        if len(active) > peak.count:
            jobs = tuple(sorted(active_run.job for active_run in active))
            peak = ConcurrencyPeak(len(active), moment, jobs)
    return peak


def _gap_violations(
    runs: Sequence[Run], min_gap: timedelta
) -> tuple[GapViolation, ...]:
    by_job: dict[str, list[Run]] = {}
    for run in runs:
        by_job.setdefault(run.job, []).append(run)
    violations = [
        GapViolation(job, previous, following, following.start - previous.end)
        for job, job_runs in by_job.items()
        for previous, following in pairwise(job_runs)
        if following.start - previous.end < min_gap
    ]
    violations.sort(key=lambda item: (item.following.start, item.job))
    return tuple(violations)
