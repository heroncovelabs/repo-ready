"""Simulate cron jobs over a UTC period and verify the resulting schedule.

Each :class:`Job` pairs a cron schedule with a run duration.  :func:`simulate`
expands every job into :class:`JobRun` intervals for runs *starting* inside
``[start, end)`` and reports:

* the concurrency peak -- the largest number of simultaneously running jobs,
  the first moment it is reached and which jobs are running then;
* collisions between runs and :class:`MaintenanceWindow` periods;
* minimum-gap violations, where a job with ``min_gap`` starts again less than
  ``min_gap`` after its previous run ended (overlapping runs give a negative
  gap).

All intervals are half-open, so a run ending exactly when another run or a
window begins does not overlap it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from .cron_parser_l23_a06 import CronExpression, as_utc, parse_cron


@dataclass(frozen=True)
class Job:
    """A named cron schedule whose runs each last ``duration``."""

    name: str
    schedule: CronExpression
    duration: timedelta
    min_gap: timedelta | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("job name must not be empty")
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")
        if self.min_gap is not None and self.min_gap < timedelta(0):
            raise ValueError(f"job {self.name!r}: min_gap must not be negative")

    @classmethod
    def from_cron(
        cls,
        name: str,
        expression: str,
        duration: timedelta,
        min_gap: timedelta | None = None,
    ) -> Job:
        """Build a job from cron text; raises ``CronParseError`` if malformed."""
        return cls(name, parse_cron(expression), duration, min_gap)


@dataclass(frozen=True)
class MaintenanceWindow:
    """A period ``[start, end)`` during which no job should run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", as_utc(self.start))
        object.__setattr__(self, "end", as_utc(self.end))
        if self.end <= self.start:
            raise ValueError(f"window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class JobRun:
    job: str
    start: datetime
    end: datetime

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class ConcurrencyPeak:
    """``count`` jobs run at once from ``at``; ``at`` is ``None`` with no runs."""

    count: int
    at: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class WindowCollision:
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
    collisions: tuple[WindowCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def concurrency_exceeded(self) -> bool:
        return self.max_concurrency is not None and self.peak.count > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)


def simulate(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Expand ``jobs`` over ``[start, end)`` and check the resulting runs."""
    jobs = tuple(jobs)
    windows = tuple(windows)
    start, end = as_utc(start), as_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs_by_job = {job.name: _expand(job, start, end) for job in jobs}
    runs = tuple(
        sorted(
            (run for job_runs in runs_by_job.values() for run in job_runs),
            key=lambda run: (run.start, run.job),
        )
    )
    collisions = tuple(
        WindowCollision(run, window)
        for run in runs
        for window in windows
        if run.overlaps(window.start, window.end)
    )
    return SimulationReport(
        runs=runs,
        peak=_find_peak(runs),
        collisions=collisions,
        gap_violations=tuple(
            violation
            for job in jobs
            for violation in _gap_violations(job, runs_by_job[job.name])
        ),
        max_concurrency=max_concurrency,
    )


def _expand(job: Job, start: datetime, end: datetime) -> list[JobRun]:
    runs = []
    # Fire times are strictly after the given moment, so look back one minute
    # to include a run scheduled exactly at ``start``.
    for fire in job.schedule.iter_fire_times(start - timedelta(minutes=1)):
        if fire >= end:
            break
        if fire >= start:
            runs.append(JobRun(job.name, fire, fire + job.duration))
    return runs


def _find_peak(runs: tuple[JobRun, ...]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant: intervals are half-open.
    events = sorted(
        [(run.start, 1, run) for run in runs] + [(run.end, 0, run) for run in runs],
        key=lambda event: (event[0], event[1]),
    )
    active: list[JobRun] = []
    peak = ConcurrencyPeak(0, None, ())
    for moment, is_start, run in events:
        if not is_start:
            active.remove(run)
            continue
        active.append(run)
        if len(active) > peak.count:
            peak = ConcurrencyPeak(len(active), moment, tuple(sorted(r.job for r in active)))
    return peak


def _gap_violations(job: Job, runs: list[JobRun]) -> list[GapViolation]:
    if job.min_gap is None:
        return []
    violations = []
    for previous, following in zip(runs, runs[1:]):
        gap = following.start - previous.end
        if gap < job.min_gap:
            violations.append(GapViolation(job.name, previous, following, gap, job.min_gap))
    return violations
