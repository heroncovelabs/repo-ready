"""Simulate cron-scheduled jobs and verify them against operational limits.

Each :class:`Job` pairs a cron schedule with a run ``duration`` and an
optional ``min_gap``: the idle time required between the end of one run and
the start of the job's next run.  :func:`simulate_schedule` expands every job
into its runs over a ``[start, end)`` UTC horizon and reports

* the concurrency peak — the most runs active at once, when it is first
  reached and which jobs are running (runs are half-open, so a run ending at
  the instant another starts does not overlap it);
* maintenance-window collisions — runs that overlap a
  :class:`MaintenanceWindow`;
* minimum-gap violations — consecutive runs of one job closer than its
  ``min_gap``.

The report depends only on its inputs, never on job or window order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import takewhile

from repo_ready.cron_parser_l23_b06 import CronExpression, parse_cron, to_utc


class ScheduleError(ValueError):
    """Raised for invalid jobs, windows or simulation horizons."""


@dataclass(frozen=True)
class Job:
    """A named cron job; a string ``schedule`` is parsed with :func:`parse_cron`."""

    name: str
    schedule: CronExpression | str
    duration: timedelta
    min_gap: timedelta | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ScheduleError("job name must be non-empty")
        if isinstance(self.schedule, str):
            object.__setattr__(self, "schedule", parse_cron(self.schedule))
        if self.duration <= timedelta(0):
            raise ScheduleError(f"job {self.name!r}: duration must be positive")
        if self.min_gap is not None and self.min_gap < timedelta(0):
            raise ScheduleError(f"job {self.name!r}: min_gap must not be negative")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open ``[start, end)`` UTC interval during which no job may run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ScheduleError(f"window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class JobRun:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    """The highest number of simultaneous runs; ``at`` is ``None`` when nothing ran."""

    count: int
    at: datetime | None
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
class ScheduleReport:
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


def simulate_schedule(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` firing in ``[start, end)`` and verify the result.

    Runs that start inside the horizon are simulated in full, even if they
    finish after ``end``.  ``max_concurrency``, when given, is the limit the
    concurrency peak is checked against.
    """
    jobs = sorted(jobs, key=lambda job: job.name)
    names = [job.name for job in jobs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ScheduleError(f"duplicate job names: {', '.join(duplicates)}")
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ScheduleError("simulation end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ScheduleError("max_concurrency must be at least 1")

    runs_by_job = {job.name: _expand_runs(job, start, end) for job in jobs}
    runs = tuple(
        sorted(
            (run for job_runs in runs_by_job.values() for run in job_runs),
            key=lambda run: (run.start, run.job),
        )
    )
    windows = sorted(windows, key=lambda window: (window.start, window.end, window.name))
    collisions = tuple(
        MaintenanceCollision(run, window)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    )
    gap_violations = tuple(
        violation
        for job in jobs
        if job.min_gap is not None
        for violation in _gap_violations(job.name, runs_by_job[job.name], job.min_gap)
    )
    return ScheduleReport(
        runs=runs,
        peak=_concurrency_peak(runs),
        collisions=collisions,
        gap_violations=gap_violations,
        max_concurrency=max_concurrency,
    )


def _expand_runs(job: Job, start: datetime, end: datetime) -> list[JobRun]:
    fire_times = takewhile(
        lambda moment: moment < end, job.schedule.iter_fire_times(start, inclusive=True)
    )
    return [JobRun(job.name, moment, moment + job.duration) for moment in fire_times]


def _gap_violations(name: str, runs: list[JobRun], required: timedelta) -> list[GapViolation]:
    violations = []
    for previous, following in zip(runs, runs[1:]):
        gap = following.start - previous.end
        if gap < required:
            violations.append(GapViolation(name, previous, following, gap, required))
    return violations


def _concurrency_peak(runs: tuple[JobRun, ...]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant: runs are half-open intervals.
    events = sorted(
        [(run.start, 1, run.job) for run in runs] + [(run.end, 0, run.job) for run in runs]
    )
    active: Counter[str] = Counter()
    peak = ConcurrencyPeak(0, None, ())
    for moment, is_start, job in events:
        if not is_start:
            active[job] -= 1
            continue
        active[job] += 1
        count = active.total()
        if count > peak.count:
            peak = ConcurrencyPeak(count, moment, tuple(sorted(active.elements())))
    return peak
