"""Simulate multiple cron jobs and verify them against operational constraints.

:func:`verify_schedule` expands every :class:`ScheduledJob` into concrete runs
whose start lies in ``[start, end)``; each run occupies the half-open interval
``[fire_time, fire_time + duration)``.  The resulting :class:`ScheduleReport`
lists:

* the concurrency peak - the most runs active at once, when that level is
  first reached and which jobs are running;
* maintenance collisions - runs overlapping a :class:`MaintenanceWindow`;
* minimum-gap violations - consecutive runs of the same job separated by less
  than ``min_gap_minutes`` (overlapping runs have a negative gap).

All times are UTC (naive datetimes are treated as UTC) and every result is
sorted, so the report depends only on the inputs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_d06 import CronExpression, parse_cron, to_utc


class ScheduleError(ValueError):
    """Raised for invalid jobs, windows or simulation parameters."""


@dataclass(frozen=True)
class ScheduledJob:
    """A named cron job that runs for ``duration_minutes`` each time it fires."""

    name: str
    expression: str
    duration_minutes: int
    cron: CronExpression = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ScheduleError("job name must be a non-empty string")
        if (
            isinstance(self.duration_minutes, bool)
            or not isinstance(self.duration_minutes, int)
            or self.duration_minutes < 1
        ):
            raise ScheduleError(f"job {self.name!r}: duration_minutes must be a positive integer")
        object.__setattr__(self, "cron", parse_cron(self.expression))


@dataclass(frozen=True)
class MaintenanceWindow:
    """A named half-open UTC interval ``[start, end)`` during which jobs must not run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ScheduleError(f"maintenance window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class JobRun:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    """The highest number of simultaneous runs; ``at`` is ``None`` when nothing runs."""

    count: int
    at: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    window: str
    run: JobRun


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: JobRun
    following: JobRun
    gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[JobRun, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def ok(self) -> bool:
        """True when no constraint is violated."""
        within_limit = self.max_concurrency is None or self.peak.count <= self.max_concurrency
        return within_limit and not self.collisions and not self.gap_violations


def verify_schedule(
    jobs: Iterable[ScheduledJob],
    start: datetime,
    end: datetime,
    *,
    maintenance_windows: Iterable[MaintenanceWindow] = (),
    min_gap_minutes: int = 0,
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` firing in ``[start, end)`` and check them against the constraints."""
    jobs = tuple(jobs)
    windows = tuple(maintenance_windows)
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ScheduleError("simulation end must be after start")
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, int) or min_gap_minutes < 0:
        raise ScheduleError("min_gap_minutes must be a non-negative integer")
    if max_concurrency is not None and (
        isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1
    ):
        raise ScheduleError("max_concurrency must be a positive integer or None")
    names = [job.name for job in jobs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ScheduleError(f"duplicate job names: {', '.join(duplicates)}")

    runs_by_job = {job.name: _simulate_job(job, start, end) for job in jobs}
    runs = tuple(sorted((run for runs in runs_by_job.values() for run in runs), key=_run_key))
    return ScheduleReport(
        runs=runs,
        peak=_concurrency_peak(runs),
        collisions=_maintenance_collisions(runs, windows),
        gap_violations=_gap_violations(runs_by_job, min_gap_minutes),
        max_concurrency=max_concurrency,
    )


def _run_key(run: JobRun) -> tuple[datetime, str]:
    return run.start, run.job


def _simulate_job(job: ScheduledJob, start: datetime, end: datetime) -> list[JobRun]:
    duration = timedelta(minutes=job.duration_minutes)
    runs = []
    for fire in job.cron.iter_fire_times(start, inclusive=True):
        if fire >= end:
            break
        runs.append(JobRun(job.name, fire, fire + duration))
    return runs


def _concurrency_peak(runs: tuple[JobRun, ...]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant because intervals are half-open.
    events = sorted(
        [(run.end, 0, run) for run in runs] + [(run.start, 1, run) for run in runs],
        key=lambda event: (event[0], event[1], _run_key(event[2])),
    )
    active: set[JobRun] = set()
    peak = ConcurrencyPeak(0, None, ())
    for moment, is_start, run in events:
        if not is_start:
            active.discard(run)
            continue
        active.add(run)
        if len(active) > peak.count:
            peak = ConcurrencyPeak(len(active), moment, tuple(sorted(r.job for r in active)))
    return peak


def _maintenance_collisions(
    runs: tuple[JobRun, ...], windows: tuple[MaintenanceWindow, ...]
) -> tuple[MaintenanceCollision, ...]:
    collisions = [
        MaintenanceCollision(window.name, run)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    ]
    return tuple(sorted(collisions, key=lambda c: (_run_key(c.run), c.window)))


def _gap_violations(
    runs_by_job: dict[str, list[JobRun]], min_gap_minutes: int
) -> tuple[GapViolation, ...]:
    violations = []
    for job, runs in runs_by_job.items():
        for previous, following in zip(runs, runs[1:]):
            gap = int((following.start - previous.end).total_seconds() // 60)
            if gap < min_gap_minutes:
                violations.append(GapViolation(job, previous, following, gap))
    return tuple(sorted(violations, key=lambda v: _run_key(v.following)))
