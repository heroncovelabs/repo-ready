"""Simulate several cron jobs over a UTC horizon and verify their schedules.

Each :class:`Job` fires on a cron expression and runs for a fixed duration,
so every fire time becomes a half-open :class:`Run` interval ``[start, end)``.
:func:`simulate` expands all runs starting inside ``[start, end)`` and
reports:

* the concurrency peak: the largest number of simultaneously active runs,
  the first instant it is reached and the jobs involved;
* maintenance-window collisions: runs overlapping a :class:`MaintenanceWindow`;
* minimum-gap violations: consecutive runs of a job whose idle time (next
  start minus previous end) is below the job's ``min_gap``.  A negative gap
  means the job overlaps itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_a06 import CronExpression, parse_cron, to_utc


@dataclass(frozen=True)
class Job:
    """A named cron job; ``min_gap`` is the required idle time between runs."""

    name: str
    schedule: CronExpression
    duration: timedelta
    min_gap: timedelta = timedelta(0)

    @classmethod
    def from_cron(
        cls, name: str, expression: str, duration: timedelta, min_gap: timedelta = timedelta(0)
    ) -> Job:
        return cls(name, parse_cron(expression), duration, min_gap)

    def __post_init__(self) -> None:
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")
        if self.min_gap < timedelta(0):
            raise ValueError(f"job {self.name!r}: min_gap must not be negative")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval ``[start, end)`` during which no job may run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.start >= self.end:
            raise ValueError(f"window {self.name!r}: start must be before end")


@dataclass(frozen=True)
class Run:
    job: str
    start: datetime
    end: datetime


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
    peak_at: datetime | None
    peak_jobs: tuple[str, ...]
    window_collisions: tuple[WindowCollision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def has_conflicts(self) -> bool:
        return bool(self.window_collisions or self.gap_violations)


def simulate(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    windows: Sequence[MaintenanceWindow] = (),
) -> SimulationReport:
    """Simulate ``jobs`` for runs starting in ``[start, end)`` and verify them."""
    start, end = to_utc(start), to_utc(end)
    if start >= end:
        raise ValueError("simulation start must be before end")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs_by_job = {job.name: _expand_runs(job, start, end) for job in jobs}
    runs = tuple(sorted((run for runs in runs_by_job.values() for run in runs), key=_run_key))
    peak, peak_at, peak_jobs = _concurrency_peak(runs)
    collisions = tuple(
        WindowCollision(run, window.name)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    )
    violations = tuple(
        violation for job in jobs for violation in _gap_violations(job, runs_by_job[job.name])
    )
    return SimulationReport(runs, peak, peak_at, peak_jobs, collisions, violations)


def _expand_runs(job: Job, start: datetime, end: datetime) -> list[Run]:
    runs = []
    # Fire times are strictly after the argument, so step back to include ``start``.
    for fire in job.schedule.iter_fire_times(start - timedelta(microseconds=1)):
        if fire >= end:
            break
        runs.append(Run(job.name, fire, fire + job.duration))
    return runs


def _concurrency_peak(runs: Sequence[Run]) -> tuple[int, datetime | None, tuple[str, ...]]:
    # Ends sort before starts at the same instant because runs are half-open.
    events = sorted(
        [(run.start, 1, index) for index, run in enumerate(runs)]
        + [(run.end, 0, index) for index, run in enumerate(runs)]
    )
    active: set[int] = set()
    peak, peak_at, peak_jobs = 0, None, ()
    for moment, is_start, index in events:
        if not is_start:
            active.discard(index)
            continue
        active.add(index)
        if len(active) > peak:
            peak, peak_at = len(active), moment
            peak_jobs = tuple(sorted(runs[i].job for i in active))
    return peak, peak_at, peak_jobs


def _gap_violations(job: Job, runs: Sequence[Run]) -> list[GapViolation]:
    violations = []
    for previous, following in zip(runs, runs[1:]):
        gap = following.start - previous.end
        if gap < job.min_gap:
            violations.append(GapViolation(job.name, previous, following, gap, job.min_gap))
    return violations


def _run_key(run: Run) -> tuple[datetime, str]:
    return run.start, run.job

