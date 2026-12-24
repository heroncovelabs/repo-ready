"""Multi-job cron overlap simulator and maintenance-window conflict verifier.

:func:`simulate_schedule` expands each :class:`Job`'s cron expression over a
half-open UTC horizon ``[start, end)`` and reports:

- the concurrency peak: the largest number of job runs active at the same
  instant, the first instant it is reached and the job names involved;
- maintenance-window collisions: job runs overlapping a
  :class:`MaintenanceWindow`;
- minimum-gap violations: consecutive starts of the same job closer together
  than ``min_gap_minutes``.

A run occupies ``[fire, fire + duration_minutes)``.  Runs that merely touch
(one ends exactly when another starts) do not overlap.  Output is ordered and
deterministic for identical inputs.

Invalid arguments raise :class:`ScheduleInputError` (a ``ValueError``) with a
message naming the problem; wrongly typed arguments raise ``TypeError``.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from repo_ready.cron_parser_l23_b06 import CronParseError, next_fire_times, parse_cron

__all__ = [
    "Job",
    "MaintenanceWindow",
    "JobRun",
    "ConcurrencyPeak",
    "WindowCollision",
    "GapViolation",
    "ScheduleReport",
    "ScheduleInputError",
    "simulate_schedule",
]


class ScheduleInputError(ValueError):
    """Raised for an invalid job, window, horizon or gap argument."""


@dataclass(frozen=True)
class Job:
    """A named cron job; each run lasts ``duration_minutes``."""

    name: str
    expression: str
    duration_minutes: int = 1


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval ``[start, end)`` during which jobs must not run."""

    name: str
    start: _dt.datetime
    end: _dt.datetime


@dataclass(frozen=True)
class JobRun:
    """One simulated run of a job: ``[start, end)`` in UTC."""

    job: str
    start: _dt.datetime
    end: _dt.datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    """The highest number of simultaneously active runs and where it first occurs."""

    time: _dt.datetime
    concurrent: int
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class WindowCollision:
    """A job run overlapping a maintenance window."""

    window: str
    run: JobRun


@dataclass(frozen=True)
class GapViolation:
    """Two consecutive starts of one job closer than the required minimum gap."""

    job: str
    first: _dt.datetime
    second: _dt.datetime
    gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    """Result of :func:`simulate_schedule`.

    ``peak`` is ``None`` when no run occurs in the horizon.
    """

    runs: tuple[JobRun, ...]
    peak: ConcurrencyPeak | None
    collisions: tuple[WindowCollision, ...] = field(default_factory=tuple)
    gap_violations: tuple[GapViolation, ...] = field(default_factory=tuple)

    @property
    def has_conflicts(self) -> bool:
        """True when there is any window collision or gap violation."""
        return bool(self.collisions or self.gap_violations)


def _check_datetime(label: str, value: object) -> _dt.datetime:
    if not isinstance(value, _dt.datetime):
        raise TypeError(f"{label} must be a datetime")
    if value.tzinfo is None:
        return value.replace(tzinfo=_dt.timezone.utc)
    if value.utcoffset() != _dt.timedelta(0):
        raise ScheduleInputError(f"{label} must be in UTC")
    return value.astimezone(_dt.timezone.utc)


def _check_jobs(jobs: Iterable[Job]) -> list[Job]:
    ordered = list(jobs)
    seen: set[str] = set()
    for job in ordered:
        if not isinstance(job, Job):
            raise TypeError("jobs must contain Job instances")
        if not job.name or not job.name.strip():
            raise ScheduleInputError("job name must not be blank")
        if job.name in seen:
            raise ScheduleInputError(f"duplicate job name {job.name!r}")
        seen.add(job.name)
        if isinstance(job.duration_minutes, bool) or not isinstance(job.duration_minutes, int):
            raise TypeError(f"duration_minutes of job {job.name!r} must be an int")
        if job.duration_minutes < 1:
            raise ScheduleInputError(
                f"duration_minutes of job {job.name!r} must be at least 1"
            )
        try:
            parse_cron(job.expression)
        except CronParseError as exc:
            raise ScheduleInputError(
                f"job {job.name!r} has an invalid cron expression: {exc}"
            ) from exc
    return ordered


def _check_windows(windows: Iterable[MaintenanceWindow]) -> list[MaintenanceWindow]:
    checked: list[MaintenanceWindow] = []
    for window in windows:
        if not isinstance(window, MaintenanceWindow):
            raise TypeError("windows must contain MaintenanceWindow instances")
        if not window.name or not window.name.strip():
            raise ScheduleInputError("maintenance window name must not be blank")
        start = _check_datetime("window start", window.start)
        end = _check_datetime("window end", window.end)
        if start >= end:
            raise ScheduleInputError(
                f"maintenance window {window.name!r} must end after it starts"
            )
        checked.append(
            MaintenanceWindow(name=window.name, start=start, end=end)
        )
    return checked


def _expand_runs(job: Job, start: _dt.datetime, end: _dt.datetime) -> list[JobRun]:
    """Return every run of ``job`` starting in ``[start, end)``."""
    expression = parse_cron(job.expression)
    runs: list[JobRun] = []
    # next_fire_times is strictly after its argument, so step back one minute
    # to include a fire time that falls exactly on ``start``.
    cursor = start - _dt.timedelta(minutes=1)
    while True:
        fire = next_fire_times(expression, cursor, 1)[0]
        if fire >= end:
            break
        runs.append(
            JobRun(
                job=job.name,
                start=fire,
                end=fire + _dt.timedelta(minutes=job.duration_minutes),
            )
        )
        cursor = fire
    return runs


def _overlaps(a_start: _dt.datetime, a_end: _dt.datetime,
              b_start: _dt.datetime, b_end: _dt.datetime) -> bool:
    """Half-open interval overlap: touching intervals do not overlap."""
    return a_start < b_end and b_start < a_end


def _find_peak(runs: Sequence[JobRun]) -> ConcurrencyPeak | None:
    if not runs:
        return None
    # Sweep events; at an equal instant ends (False) sort before starts (True),
    # so a run ending exactly when another starts does not count as concurrent.
    events: list[tuple[_dt.datetime, bool, str]] = []
    for run in runs:
        events.append((run.start, True, run.job))
        events.append((run.end, False, run.job))
    events.sort(key=lambda event: (event[0], event[1]))

    active: dict[str, int] = {}
    best: ConcurrencyPeak | None = None
    for moment, is_start, job in events:
        if is_start:
            active[job] = active.get(job, 0) + 1
            total = sum(active.values())
            if best is None or total > best.concurrent:
                best = ConcurrencyPeak(
                    time=moment,
                    concurrent=total,
                    jobs=tuple(sorted(name for name, count in active.items() if count)),
                )
        else:
            active[job] -= 1
            if active[job] == 0:
                del active[job]
    return best


def _find_gaps(runs: Sequence[JobRun], min_gap_minutes: int) -> list[GapViolation]:
    violations: list[GapViolation] = []
    by_job: dict[str, list[JobRun]] = {}
    for run in runs:
        by_job.setdefault(run.job, []).append(run)
    for job in sorted(by_job):
        ordered = sorted(by_job[job], key=lambda run: run.start)
        for previous, current in zip(ordered, ordered[1:]):
            gap = int((current.start - previous.start).total_seconds() // 60)
            if gap < min_gap_minutes:
                violations.append(
                    GapViolation(
                        job=job,
                        first=previous.start,
                        second=current.start,
                        gap_minutes=gap,
                    )
                )
    return violations


def simulate_schedule(
    jobs: Iterable[Job],
    start: _dt.datetime,
    end: _dt.datetime,
    windows: Iterable[MaintenanceWindow] = (),
    min_gap_minutes: int = 0,
) -> ScheduleReport:
    """Simulate ``jobs`` over the UTC horizon ``[start, end)``.

    Args:
        jobs: the jobs to expand; names must be unique and non-blank.
        start: inclusive horizon start (naive or UTC-aware).
        end: exclusive horizon end; must be after ``start``.
        windows: maintenance windows to check runs against.
        min_gap_minutes: required minimum minutes between consecutive starts of
            the same job; 0 disables gap checking.

    Raises:
        TypeError: for wrongly typed arguments.
        ScheduleInputError: for an invalid job, window, horizon or gap value.
    """
    job_list = _check_jobs(jobs)
    window_list = _check_windows(windows)
    start_dt = _check_datetime("start", start)
    end_dt = _check_datetime("end", end)
    if start_dt >= end_dt:
        raise ScheduleInputError("end must be after start")
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, int):
        raise TypeError("min_gap_minutes must be an int")
    if min_gap_minutes < 0:
        raise ScheduleInputError("min_gap_minutes must not be negative")

    runs: list[JobRun] = []
    for job in job_list:
        runs.extend(_expand_runs(job, start_dt, end_dt))
    runs.sort(key=lambda run: (run.start, run.job))

    collisions = tuple(
        WindowCollision(window=window.name, run=run)
        for window in window_list
        for run in runs
        if _overlaps(run.start, run.end, window.start, window.end)
    )
    collisions = tuple(sorted(
        collisions,
        key=lambda c: (c.run.start, c.run.job, c.window),
    ))
    gaps = tuple(_find_gaps(runs, min_gap_minutes)) if min_gap_minutes else ()

    return ScheduleReport(
        runs=tuple(runs),
        peak=_find_peak(runs),
        collisions=collisions,
        gap_violations=gaps,
    )
