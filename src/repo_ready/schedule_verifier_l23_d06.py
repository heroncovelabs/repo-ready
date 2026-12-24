"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

:func:`simulate` expands each :class:`Job` into its fire times inside a UTC
horizon ``[start, end)`` and reports:

- **concurrency peaks**: the largest number of jobs whose runs overlap at
  any instant, with the instant where the peak first occurs;
- **maintenance collisions**: runs that overlap a :class:`MaintenanceWindow`;
- **minimum-gap violations**: consecutive runs of the same job that start
  closer together than the job's ``min_gap`` (the gap is measured from the
  end of one run to the start of the next).

Each run occupies ``[fire, fire + duration)``.  Intervals are half-open, so a
run ending exactly when another starts does not overlap it.

Inputs are validated; malformed values raise ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import (
    CronExpression,
    next_fire_times,
)

__all__ = [
    "Job",
    "MaintenanceWindow",
    "Run",
    "Collision",
    "GapViolation",
    "SimulationReport",
    "simulate",
]

# Safety bound on the number of runs expanded per job in one simulation.
_MAX_RUNS_PER_JOB = 100_000


@dataclass(frozen=True)
class Job:
    """A scheduled job: a cron expression, a run duration and an optional gap.

    ``min_gap`` is the minimum allowed time between the end of one run and the
    start of the next run of the same job; zero disables the check.
    """

    name: str
    cron: str | CronExpression
    duration: timedelta
    min_gap: timedelta = timedelta(0)


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval ``[start, end)`` during which jobs must not run."""

    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Run:
    """One expanded run of a job: ``[start, end)`` in UTC."""

    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Collision:
    """A run that overlaps a maintenance window."""

    job: str
    window: str
    run_start: datetime
    run_end: datetime


@dataclass(frozen=True)
class GapViolation:
    """Two consecutive runs of ``job`` separated by less than ``min_gap``."""

    job: str
    first_end: datetime
    second_start: datetime
    gap: timedelta
    min_gap: timedelta


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate`.

    ``peak_concurrency`` is the maximum number of overlapping runs and
    ``peak_at`` the first instant it is reached (``None`` when there are no
    runs).  ``runs`` are sorted by ``(start, job)``.
    """

    runs: tuple[Run, ...] = field(default_factory=tuple)
    peak_concurrency: int = 0
    peak_at: datetime | None = None
    collisions: tuple[Collision, ...] = field(default_factory=tuple)
    gap_violations: tuple[GapViolation, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when there are no maintenance collisions and no gap violations."""
        return not self.collisions and not self.gap_violations


def _require_utc(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must be a timezone-aware UTC datetime")
    return value.astimezone(timezone.utc)


def _require_duration(value: object, label: str, allow_zero: bool) -> timedelta:
    if not isinstance(value, timedelta):
        raise TypeError(f"{label} must be a timedelta")
    if value < timedelta(0) or (value == timedelta(0) and not allow_zero):
        raise ValueError(f"{label} must be positive")
    return value


def _validate_jobs(jobs: Iterable[Job]) -> list[Job]:
    if isinstance(jobs, (str, bytes)) or not isinstance(jobs, Iterable):
        raise TypeError("jobs must be an iterable of Job")
    checked: list[Job] = []
    names: set[str] = set()
    for job in jobs:
        if not isinstance(job, Job):
            raise TypeError("jobs must contain Job instances")
        if not isinstance(job.name, str) or not job.name.strip():
            raise ValueError("job name must be a non-blank string")
        if job.name in names:
            raise ValueError(f"duplicate job name {job.name!r}")
        names.add(job.name)
        _require_duration(job.duration, f"duration of job {job.name!r}", False)
        _require_duration(job.min_gap, f"min_gap of job {job.name!r}", True)
        checked.append(job)
    return checked


def _validate_windows(windows: Iterable[MaintenanceWindow]) -> list[MaintenanceWindow]:
    if isinstance(windows, (str, bytes)) or not isinstance(windows, Iterable):
        raise TypeError("windows must be an iterable of MaintenanceWindow")
    checked: list[MaintenanceWindow] = []
    for window in windows:
        if not isinstance(window, MaintenanceWindow):
            raise TypeError("windows must contain MaintenanceWindow instances")
        start = _require_utc(window.start, f"start of window {window.name!r}")
        end = _require_utc(window.end, f"end of window {window.name!r}")
        if end <= start:
            raise ValueError(f"window {window.name!r} must end after it starts")
        checked.append(
            MaintenanceWindow(name=window.name, start=start, end=end)
        )
    return checked


def _expand_runs(job: Job, start: datetime, end: datetime) -> list[Run]:
    """Expand ``job`` into runs whose fire time lies in ``[start, end)``."""
    # next_fire_times is strictly after its start; begin one minute early so
    # a fire exactly at ``start`` is included.
    cursor = start - timedelta(minutes=1)
    runs: list[Run] = []
    while True:
        batch = next_fire_times(job.cron, cursor, 500)
        if not batch:
            break
        for fire in batch:
            if fire >= end:
                return runs
            if fire >= start:
                runs.append(Run(job=job.name, start=fire, end=fire + job.duration))
            if len(runs) > _MAX_RUNS_PER_JOB:
                raise ValueError("too many runs in horizon; narrow the window")
        cursor = batch[-1]
    return runs


def simulate(
    jobs: Iterable[Job],
    windows: Iterable[MaintenanceWindow],
    start: datetime,
    end: datetime,
) -> SimulationReport:
    """Simulate ``jobs`` over the UTC horizon ``[start, end)``.

    Raises:
        TypeError: for wrongly typed jobs, windows, datetimes.
        ValueError: for duplicate or blank job names, non-positive durations,
            negative gaps, an empty horizon, or windows that end before they start.
    """
    horizon_start = _require_utc(start, "start")
    horizon_end = _require_utc(end, "end")
    if horizon_end <= horizon_start:
        raise ValueError("end must be after start")
    job_list = _validate_jobs(jobs)
    window_list = _validate_windows(windows)

    runs: list[Run] = []
    gaps: list[GapViolation] = []
    for job in job_list:
        job_runs = _expand_runs(job, horizon_start, horizon_end)
        runs.extend(job_runs)
        for previous, current in zip(job_runs, job_runs[1:]):
            gap = current.start - previous.end
            if gap < job.min_gap:
                gaps.append(
                    GapViolation(
                        job=job.name,
                        first_end=previous.end,
                        second_start=current.start,
                        gap=gap,
                        min_gap=job.min_gap,
                    )
                )
    runs.sort(key=lambda run: (run.start, run.job))
    gaps.sort(key=lambda violation: (violation.second_start, violation.job))

    collisions: list[Collision] = []
    for run in runs:
        for window in window_list:
            if run.start < window.end and window.start < run.end:
                collisions.append(
                    Collision(
                        job=run.job,
                        window=window.name,
                        run_start=run.start,
                        run_end=run.end,
                    )
                )

    peak, peak_at = _peak_concurrency(runs)
    return SimulationReport(
        runs=tuple(runs),
        peak_concurrency=peak,
        peak_at=peak_at,
        collisions=tuple(collisions),
        gap_violations=tuple(gaps),
    )


def _peak_concurrency(runs: list[Run]) -> tuple[int, datetime | None]:
    """Return the maximum overlap and the first instant it is reached.

    Sweep over events; at equal instants ends are processed before starts so
    back-to-back runs do not count as overlapping.
    """
    events: list[tuple[datetime, int]] = []
    for run in runs:
        events.append((run.start, 1))
        events.append((run.end, -1))
    events.sort(key=lambda event: (event[0], event[1]))
    active = 0
    peak = 0
    peak_at: datetime | None = None
    for instant, delta in events:
        active += delta
        if delta == 1 and active > peak:
            peak = active
            peak_at = instant
    return peak, peak_at
