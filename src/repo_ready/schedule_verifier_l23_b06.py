"""Simulate cron jobs over a UTC period and verify their schedules.

:func:`simulate` expands every :class:`ScheduledJob` into the runs that start
inside ``[start, end)``; each run occupies the half-open interval
``[fire_time, fire_time + duration)``.  The resulting :class:`SimulationReport`
records:

* the peak number of simultaneously running jobs and every interval at which
  that peak is reached;
* every run overlapping a :class:`MaintenanceWindow`;
* every pair of consecutive runs of the same job whose gap (next start minus
  previous end) is below that job's ``min_gap``.  A run that is still going
  when the next one starts has a negative gap and is always a violation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_b06 import CronExpression, parse_cron, to_utc


class ScheduleVerifierError(ValueError):
    """Raised for invalid jobs, windows or simulation periods."""


@dataclass(frozen=True)
class ScheduledJob:
    """A named cron job; ``schedule`` strings are parsed on construction."""

    name: str
    schedule: CronExpression
    duration: timedelta
    min_gap: timedelta = timedelta(0)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ScheduleVerifierError("job name must be a non-empty string")
        if isinstance(self.schedule, str):
            object.__setattr__(self, "schedule", parse_cron(self.schedule))
        if self.duration <= timedelta(0):
            raise ScheduleVerifierError(f"job {self.name!r}: duration must be positive")
        if self.min_gap < timedelta(0):
            raise ScheduleVerifierError(f"job {self.name!r}: min_gap must not be negative")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval ``[start, end)`` during which no job may run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ScheduleVerifierError(f"window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class JobRun:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyInterval:
    """An interval during which ``jobs`` (one entry per run) were all running."""

    start: datetime
    end: datetime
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
    peak_concurrency: int
    peak_intervals: tuple[ConcurrencyInterval, ...]
    maintenance_collisions: tuple[MaintenanceCollision, ...] = field(default=())
    gap_violations: tuple[GapViolation, ...] = field(default=())

    @property
    def ok(self) -> bool:
        """True when no run hits a maintenance window or breaks its min gap."""
        return not self.maintenance_collisions and not self.gap_violations


def simulate(
    jobs: Sequence[ScheduledJob],
    start: datetime,
    end: datetime,
    windows: Iterable[MaintenanceWindow] = (),
) -> SimulationReport:
    """Run every job's schedule over ``[start, end)`` and report conflicts."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ScheduleVerifierError("simulation end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ScheduleVerifierError("job names must be unique")

    runs_by_job = {job.name: _expand_runs(job, start, end) for job in jobs}
    runs = tuple(sorted(
        (run for job_runs in runs_by_job.values() for run in job_runs),
        key=lambda run: (run.start, run.job),
    ))
    peak, intervals = _concurrency_peak(runs)
    windows = sorted(windows, key=lambda window: (window.start, window.name))
    collisions = tuple(
        MaintenanceCollision(run, window)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    )
    violations = tuple(
        violation
        for job in jobs
        for violation in _gap_violations(job, runs_by_job[job.name])
    )
    return SimulationReport(runs, peak, intervals, collisions, violations)


def _expand_runs(job: ScheduledJob, start: datetime, end: datetime) -> list[JobRun]:
    runs = []
    for fire in job.schedule.iter_fire_times(start - timedelta(microseconds=1)):
        if fire >= end:
            break
        runs.append(JobRun(job.name, fire, fire + job.duration))
    return runs


def _concurrency_peak(runs: Sequence[JobRun]) -> tuple[int, tuple[ConcurrencyInterval, ...]]:
    starting: defaultdict[datetime, list[str]] = defaultdict(list)
    ending: defaultdict[datetime, list[str]] = defaultdict(list)
    for run in runs:
        starting[run.start].append(run.job)
        ending[run.end].append(run.job)
    boundaries = sorted(starting.keys() | ending.keys())
    running: Counter[str] = Counter()
    peak = 0
    intervals: list[ConcurrencyInterval] = []
    for segment_start, segment_end in zip(boundaries, boundaries[1:]):
        running.subtract(ending[segment_start])
        running.update(starting[segment_start])
        count = running.total()
        if count == 0 or count < peak:
            continue
        active = tuple(sorted(running.elements()))
        if len(active) > peak:
            peak = len(active)
            intervals = []
        if intervals and intervals[-1].end == segment_start and intervals[-1].jobs == active:
            intervals[-1] = ConcurrencyInterval(intervals[-1].start, segment_end, active)
        else:
            intervals.append(ConcurrencyInterval(segment_start, segment_end, active))
    return peak, tuple(intervals)


def _gap_violations(job: ScheduledJob, runs: Sequence[JobRun]) -> Iterable[GapViolation]:
    for previous, following in zip(runs, runs[1:]):
        gap = following.start - previous.end
        if gap < job.min_gap:
            yield GapViolation(job.name, previous, following, gap, job.min_gap)
