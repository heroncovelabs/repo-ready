"""Simulate overlapping cron jobs and verify them against maintenance windows.

Pure standard library.  Jobs are :class:`ScheduledJob` values: a name, a cron
expression (see :mod:`repo_ready.cron_parser_l23_c06`) and a run duration in
whole minutes (at least 1).  Each fire time starts one run that occupies the
half-open interval ``[start, start + duration)``.

:func:`verify_schedule` simulates every run starting in ``[start, end)`` and
reports:

- ``peak_concurrency`` and ``peak_at``: the largest number of simultaneously
  running jobs and the earliest instant it is reached (``0`` and ``None`` when
  nothing runs);
- ``maintenance_collisions``: runs overlapping a :class:`MaintenanceWindow`;
- ``gap_violations``: consecutive runs of the same job whose idle gap
  (next start minus previous end) is below ``min_gap_minutes``.  Overlapping
  runs of one job have a negative gap and are always reported.

All datetimes must be either naive or UTC-aware, consistently within one call.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_c06 import (
    CronParseError,
    fire_times_between,
    parse_cron,
)

__all__ = [
    "Collision",
    "GapViolation",
    "MaintenanceWindow",
    "Occurrence",
    "ScheduleReport",
    "ScheduledJob",
    "ScheduleError",
    "simulate_occurrences",
    "verify_schedule",
]


class ScheduleError(ValueError):
    """Invalid job, window or simulation input."""


@dataclass(frozen=True)
class ScheduledJob:
    """A named cron job that runs for ``duration_minutes`` at each fire time."""

    name: str
    expression: str
    duration_minutes: int


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open maintenance interval ``[start, end)``."""

    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Occurrence:
    """One simulated run of a job."""

    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Collision:
    """A run overlapping a maintenance window."""

    job: str
    window: str
    run_start: datetime
    run_end: datetime


@dataclass(frozen=True)
class GapViolation:
    """Two consecutive runs of one job separated by too small a gap."""

    job: str
    first_end: datetime
    next_start: datetime
    gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    """Result of :func:`verify_schedule`."""

    occurrences: tuple[Occurrence, ...]
    peak_concurrency: int
    peak_at: datetime | None
    maintenance_collisions: tuple[Collision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def ok(self) -> bool:
        """True when there are no maintenance collisions and no gap violations."""
        return not self.maintenance_collisions and not self.gap_violations


def _check_instant(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise ScheduleError(f"{name} must be a datetime")
    return value


def _check_range(start: datetime, end: datetime) -> None:
    if (start.tzinfo is None) != (end.tzinfo is None):
        raise ScheduleError("start and end must both be naive or both be aware")
    if end <= start:
        raise ScheduleError("end must be after start")


def _validate_jobs(jobs: Iterable[ScheduledJob]) -> list[ScheduledJob]:
    checked: list[ScheduledJob] = []
    seen: set[str] = set()
    for job in jobs:
        if not isinstance(job, ScheduledJob):
            raise ScheduleError("jobs must be ScheduledJob values")
        if not job.name or not job.name.strip():
            raise ScheduleError("job name must be non-empty")
        if job.name in seen:
            raise ScheduleError(f"duplicate job name {job.name!r}")
        seen.add(job.name)
        if isinstance(job.duration_minutes, bool) or not isinstance(
            job.duration_minutes, int
        ):
            raise ScheduleError(f"job {job.name!r}: duration must be an integer")
        if job.duration_minutes < 1:
            raise ScheduleError(f"job {job.name!r}: duration must be at least 1 minute")
        try:
            parse_cron(job.expression)
        except CronParseError as exc:
            raise ScheduleError(f"job {job.name!r}: {exc}") from exc
        checked.append(job)
    return checked


def _validate_windows(windows: Iterable[MaintenanceWindow]) -> list[MaintenanceWindow]:
    checked: list[MaintenanceWindow] = []
    for window in windows:
        if not isinstance(window, MaintenanceWindow):
            raise ScheduleError("windows must be MaintenanceWindow values")
        if not window.name or not window.name.strip():
            raise ScheduleError("window name must be non-empty")
        _check_instant(window.start, f"window {window.name!r} start")
        _check_instant(window.end, f"window {window.name!r} end")
        _check_range(window.start, window.end)
        checked.append(window)
    return checked


def simulate_occurrences(
    jobs: Iterable[ScheduledJob], start: datetime, end: datetime
) -> list[Occurrence]:
    """Return every run starting in ``[start, end)``, sorted by start then job."""
    _check_instant(start, "start")
    _check_instant(end, "end")
    _check_range(start, end)
    occurrences: list[Occurrence] = []
    for job in _validate_jobs(jobs):
        spec = parse_cron(job.expression)
        span = timedelta(minutes=job.duration_minutes)
        for fire in fire_times_between(spec, start, end):
            occurrences.append(Occurrence(job.name, fire, fire + span))
    occurrences.sort(key=lambda occ: (occ.start, occ.job))
    return occurrences


def _peak(occurrences: Sequence[Occurrence]) -> tuple[int, datetime | None]:
    events: list[tuple[datetime, int]] = []
    for occ in occurrences:
        events.append((occ.start, 1))
        events.append((occ.end, -1))
    # Ends sort before starts at the same instant: intervals are half-open.
    events.sort(key=lambda event: (event[0], event[1]))
    current = 0
    best = 0
    best_at: datetime | None = None
    for instant, delta in events:
        current += delta
        if delta > 0 and current > best:
            best = current
            best_at = instant
    return best, best_at


def _collisions(
    occurrences: Sequence[Occurrence], windows: Sequence[MaintenanceWindow]
) -> tuple[Collision, ...]:
    found: list[Collision] = []
    for occ in occurrences:
        for window in windows:
            if occ.start < window.end and window.start < occ.end:
                found.append(
                    Collision(occ.job, window.name, occ.start, occ.end)
                )
    return tuple(found)


def _gap_violations(
    occurrences: Sequence[Occurrence], min_gap_minutes: int
) -> tuple[GapViolation, ...]:
    by_job: dict[str, list[Occurrence]] = {}
    for occ in occurrences:
        by_job.setdefault(occ.job, []).append(occ)
    found: list[GapViolation] = []
    for job_name in sorted(by_job):
        runs = sorted(by_job[job_name], key=lambda occ: occ.start)
        for previous, following in zip(runs, runs[1:]):
            gap = (following.start - previous.end) // timedelta(minutes=1)
            if gap < min_gap_minutes:
                found.append(
                    GapViolation(job_name, previous.end, following.start, gap)
                )
    return tuple(found)


def verify_schedule(
    jobs: Iterable[ScheduledJob],
    windows: Iterable[MaintenanceWindow],
    start: datetime,
    end: datetime,
    min_gap_minutes: int = 0,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and check them against ``windows``.

    ``min_gap_minutes`` must be a non-negative integer.  Raises
    :class:`ScheduleError` for invalid jobs, windows, ranges or gaps.
    """
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, int):
        raise ScheduleError("min_gap_minutes must be an integer")
    if min_gap_minutes < 0:
        raise ScheduleError("min_gap_minutes must be non-negative")
    checked_windows = _validate_windows(windows)
    occurrences = simulate_occurrences(jobs, start, end)
    peak, peak_at = _peak(occurrences)
    return ScheduleReport(
        occurrences=tuple(occurrences),
        peak_concurrency=peak,
        peak_at=peak_at,
        maintenance_collisions=_collisions(occurrences, checked_windows),
        gap_violations=_gap_violations(occurrences, min_gap_minutes),
    )
