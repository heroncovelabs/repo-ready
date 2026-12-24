"""Simulate cron jobs over a UTC horizon and verify the resulting schedule.

:func:`simulate` expands every :class:`ScheduledJob` into the runs that start
inside ``[start, end)`` and reports:

* the concurrency peak: the most runs active at once, when it first happens
  and which jobs are involved;
* maintenance collisions: runs overlapping a :class:`MaintenanceWindow`;
* minimum-gap violations: consecutive runs of a job that leave less idle time
  between them than the job's ``min_gap`` (a negative gap means the runs
  overlap).

All intervals are half-open, so a run ending exactly when another run or a
window starts does not overlap it.  Runs that started before ``start`` are
not simulated.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_a06 import CronExpression


class ScheduleError(ValueError):
    """Raised for invalid jobs, windows or simulation horizons."""


@dataclass(frozen=True)
class ScheduledJob:
    """A cron-scheduled job whose every run lasts ``duration``."""

    name: str
    schedule: CronExpression
    duration: timedelta
    min_gap: timedelta | None = None

    def __post_init__(self) -> None:
        if self.duration <= timedelta(0):
            raise ScheduleError(f"job {self.name!r}: duration must be positive")
        if self.min_gap is not None and self.min_gap < timedelta(0):
            raise ScheduleError(f"job {self.name!r}: min_gap must not be negative")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A maintenance period ``[start, end)`` in which no job should run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _require_aware(self.start, self.end)
        if self.end <= self.start:
            raise ScheduleError(f"window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class JobRun:
    """One simulated execution ``[start, end)`` of a job."""

    job: str
    start: datetime
    end: datetime

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class ConcurrencyPeak:
    """The first interval ``[start, end)`` with the most simultaneous runs."""

    count: int
    start: datetime | None
    end: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: JobRun
    window: MaintenanceWindow


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: JobRun
    following: JobRun
    gap: timedelta
    required: timedelta


@dataclass(frozen=True)
class SimulationReport:
    runs: tuple[JobRun, ...]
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


def simulate(
    jobs: Sequence[ScheduledJob],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify the schedule."""
    _require_aware(start, end)
    if end <= start:
        raise ScheduleError("simulation end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ScheduleError("max_concurrency must be at least 1")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ScheduleError("job names must be unique")

    runs = sorted(
        (run for job in jobs for run in _expand(job, start, end)),
        key=lambda run: (run.start, run.job),
    )
    windows = tuple(windows)
    collisions = tuple(
        MaintenanceCollision(run, window)
        for run in runs
        for window in windows
        if run.overlaps(window.start, window.end)
    )
    return SimulationReport(
        runs=tuple(runs),
        peak=_find_peak(runs),
        collisions=collisions,
        gap_violations=_find_gap_violations(jobs, runs),
        max_concurrency=max_concurrency,
    )


def _expand(job: ScheduledJob, start: datetime, end: datetime) -> list[JobRun]:
    runs = []
    for fire in job.schedule.iter_fire_times(start, inclusive=True):
        if fire >= end:
            break
        runs.append(JobRun(job.name, fire, fire + job.duration))
    return runs


def _find_peak(runs: Sequence[JobRun]) -> ConcurrencyPeak:
    starting: defaultdict[datetime, list[JobRun]] = defaultdict(list)
    ending: defaultdict[datetime, list[JobRun]] = defaultdict(list)
    for run in runs:
        starting[run.start].append(run)
        ending[run.end].append(run)
    moments = sorted(starting.keys() | ending.keys())
    active: set[JobRun] = set()
    peak = ConcurrencyPeak(0, None, None, ())
    for index, moment in enumerate(moments):
        active.difference_update(ending[moment])
        active.update(starting[moment])
        if len(active) > peak.count:
            # Every active run ends later, so a following moment exists.
            jobs = tuple(sorted(run.job for run in active))
            peak = ConcurrencyPeak(len(active), moment, moments[index + 1], jobs)
    return peak


def _find_gap_violations(
    jobs: Sequence[ScheduledJob], runs: Sequence[JobRun]
) -> tuple[GapViolation, ...]:
    runs_by_job: defaultdict[str, list[JobRun]] = defaultdict(list)
    for run in runs:
        runs_by_job[run.job].append(run)
    violations = []
    for job in jobs:
        if job.min_gap is None:
            continue
        job_runs = runs_by_job[job.name]
        for previous, following in zip(job_runs, job_runs[1:]):
            gap = following.start - previous.end
            if gap < job.min_gap:
                violations.append(GapViolation(job.name, previous, following, gap, job.min_gap))
    return tuple(violations)


def _require_aware(*moments: datetime) -> None:
    for moment in moments:
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ScheduleError("datetimes must be timezone-aware")
