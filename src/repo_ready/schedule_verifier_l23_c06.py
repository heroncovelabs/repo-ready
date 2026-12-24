"""Simulate cron jobs over a UTC horizon and verify the resulting schedule.

:func:`simulate` expands every :class:`Job` into the runs that start inside
``[start, end)``, each lasting the job's ``duration``, and reports:

* the concurrency peak: the highest number of simultaneously active runs,
  where it first occurs and which runs make it up;
* maintenance collisions: runs overlapping a recurring
  :class:`MaintenanceWindow`;
* minimum-gap violations: consecutive runs of one job whose idle time (next
  start minus previous end) is shorter than the job's ``min_gap``.

All intervals are half-open, so a run ending exactly when another run or a
window starts does not overlap it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_c06 import ensure_utc, iter_fire_times, parse_cron


class ScheduleError(ValueError):
    """Raised for invalid jobs, windows or simulation horizons."""


@dataclass(frozen=True)
class Job:
    """A cron job; ``min_gap`` of ``None`` disables the gap check."""

    name: str
    schedule: str
    duration: timedelta
    min_gap: timedelta | None = None

    def __post_init__(self) -> None:
        _require_name(self.name, "job")
        parse_cron(self.schedule)
        _require_positive(self.duration, f"job {self.name!r} duration")
        if self.min_gap is not None and self.min_gap < timedelta(0):
            raise ScheduleError(f"job {self.name!r} min_gap must not be negative")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A recurring window opening at each fire time of ``schedule``."""

    name: str
    schedule: str
    duration: timedelta

    def __post_init__(self) -> None:
        _require_name(self.name, "maintenance window")
        parse_cron(self.schedule)
        _require_positive(self.duration, f"window {self.name!r} duration")


@dataclass(frozen=True)
class Run:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class WindowOccurrence:
    window: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    """The highest concurrency level, where it first occurs and its runs."""

    level: int
    at: datetime | None
    runs: tuple[Run, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: Run
    window: WindowOccurrence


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


def simulate(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    windows: Iterable[MaintenanceWindow] = (),
    *,
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify the schedule.

    Windows are expanded over the same horizon, including occurrences that
    opened before ``start`` but are still open at it.  ``max_concurrency``,
    when given, makes :attr:`SimulationReport.ok` fail if the peak exceeds it.
    """
    start, end = ensure_utc(start), ensure_utc(end)
    if end <= start:
        raise ScheduleError("simulation end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ScheduleError("max_concurrency must be at least 1")
    jobs = tuple(jobs)
    _require_unique((job.name for job in jobs), "job")
    windows = tuple(windows)
    _require_unique((window.name for window in windows), "maintenance window")

    runs_by_job = {
        job.name: [
            Run(job.name, fire, fire + job.duration)
            for fire in _fire_times(job.schedule, start, end)
        ]
        for job in jobs
    }
    runs = tuple(sorted(
        (run for job_runs in runs_by_job.values() for run in job_runs),
        key=lambda run: (run.start, run.job),
    ))
    occurrences = [
        WindowOccurrence(window.name, fire, fire + window.duration)
        for window in windows
        for fire in _fire_times(window.schedule, start - window.duration, end)
        if fire + window.duration > start
    ]
    return SimulationReport(
        runs=runs,
        peak=_find_peak(runs),
        collisions=tuple(
            MaintenanceCollision(run, occurrence)
            for run in runs
            for occurrence in occurrences
            if run.start < occurrence.end and occurrence.start < run.end
        ),
        gap_violations=tuple(
            violation
            for job in jobs
            if job.min_gap is not None
            for violation in _gap_violations(runs_by_job[job.name], job.min_gap)
        ),
        max_concurrency=max_concurrency,
    )


def _fire_times(schedule: str, start: datetime, end: datetime) -> Iterator[datetime]:
    """Yield fire times of ``schedule`` in ``[start, end)``."""
    for fire in iter_fire_times(parse_cron(schedule), start - timedelta(minutes=1)):
        if fire >= end:
            return
        if fire >= start:
            yield fire


def _find_peak(runs: tuple[Run, ...]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant because intervals are half-open.
    events = sorted(
        [(run.start, 1, index) for index, run in enumerate(runs)]
        + [(run.end, 0, index) for index, run in enumerate(runs)]
    )
    active: set[int] = set()
    peak = ConcurrencyPeak(0, None, ())
    for moment, is_start, index in events:
        if not is_start:
            active.discard(index)
            continue
        active.add(index)
        if len(active) > peak.level:
            peak = ConcurrencyPeak(
                len(active), moment, tuple(runs[i] for i in sorted(active))
            )
    return peak


def _gap_violations(runs: list[Run], required: timedelta) -> Iterator[GapViolation]:
    for previous, following in zip(runs, runs[1:]):
        gap = following.start - previous.end
        if gap < required:
            yield GapViolation(previous.job, previous, following, gap, required)


def _require_name(name: str, kind: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ScheduleError(f"{kind} name must be a non-empty string")


def _require_positive(duration: timedelta, what: str) -> None:
    if not isinstance(duration, timedelta) or duration <= timedelta(0):
        raise ScheduleError(f"{what} must be a positive timedelta")


def _require_unique(names: Iterable[str], kind: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ScheduleError(f"duplicate {kind} name {name!r}")
        seen.add(name)
