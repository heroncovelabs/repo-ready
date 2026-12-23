"""Overlap simulator and maintenance-window verifier for cron jobs.

Pure standard library.  :func:`simulate_schedule` expands a list of jobs into
concrete runs inside a UTC window ``[start, end)``.  Each job is a mapping with:

- ``name``: unique job name, required;
- ``cron``: a 5-field expression parsed by :mod:`repo_ready.cron_parser_l23_a06`;
- ``duration_minutes``: how long one run lasts, an integer of at least 1.

Maintenance windows are mappings with ``name``, ``start`` and ``end``, where
``start`` and ``end`` are timezone-aware datetimes and ``start < end``.

:func:`verify_schedule` reports three kinds of problems:

- concurrency peaks: the largest number of runs active at one instant, with
  the first instant it occurs.  Runs are half-open, so a run ending at
  12:00 does not overlap one starting at 12:00;
- maintenance collisions: runs that overlap a maintenance window;
- minimum-gap violations: two runs of the same job whose gap (start of the
  later run minus end of the earlier run) is below ``min_gap_minutes``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_a06 import CronSpec, next_fire_times, parse_cron

__all__ = [
    "JobRun",
    "MaintenanceCollision",
    "GapViolation",
    "ConcurrencyPeak",
    "ScheduleReport",
    "ScheduleInputError",
    "simulate_schedule",
    "verify_schedule",
]

_PAGE = 256


class ScheduleInputError(ValueError):
    """A job, window or argument is malformed."""


@dataclass(frozen=True)
class JobRun:
    """One concrete run of a job, UTC, end exclusive."""

    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    """Maximum simultaneous runs and the first instant they occur."""

    count: int
    at: datetime | None


@dataclass(frozen=True)
class MaintenanceCollision:
    """A run overlapping a maintenance window."""

    job: str
    run_start: datetime
    run_end: datetime
    window: str


@dataclass(frozen=True)
class GapViolation:
    """Two consecutive runs of one job closer together than the minimum gap."""

    job: str
    first_end: datetime
    second_start: datetime
    gap_minutes: float


@dataclass(frozen=True)
class ScheduleReport:
    """Result of :func:`verify_schedule`."""

    runs: tuple[JobRun, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...] = field(default_factory=tuple)
    gap_violations: tuple[GapViolation, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when there are no collisions and no gap violations."""
        return not self.collisions and not self.gap_violations


def _aware(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise ScheduleInputError(f"{label} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ScheduleInputError(f"{label} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _parse_jobs(jobs: Sequence[Mapping[str, object]]) -> list[tuple[str, CronSpec, timedelta]]:
    parsed: list[tuple[str, CronSpec, timedelta]] = []
    seen: set[str] = set()
    for index, job in enumerate(jobs):
        if not isinstance(job, Mapping):
            raise ScheduleInputError(f"job #{index} must be a mapping")
        name = job.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ScheduleInputError(f"job #{index} needs a non-empty name")
        if name in seen:
            raise ScheduleInputError(f"duplicate job name {name!r}")
        seen.add(name)
        duration = job.get("duration_minutes")
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 1:
            raise ScheduleInputError(f"job {name!r} duration_minutes must be an integer >= 1")
        cron = job.get("cron")
        if not isinstance(cron, str):
            raise ScheduleInputError(f"job {name!r} needs a cron string")
        parsed.append((name, parse_cron(cron), timedelta(minutes=duration)))
    return parsed


def _parse_windows(windows: Sequence[Mapping[str, object]]) -> list[tuple[str, datetime, datetime]]:
    parsed: list[tuple[str, datetime, datetime]] = []
    for index, window in enumerate(windows):
        if not isinstance(window, Mapping):
            raise ScheduleInputError(f"window #{index} must be a mapping")
        name = window.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ScheduleInputError(f"window #{index} needs a non-empty name")
        start = _aware(window.get("start"), f"window {name!r} start")
        end = _aware(window.get("end"), f"window {name!r} end")
        if end <= start:
            raise ScheduleInputError(f"window {name!r} must end after it starts")
        parsed.append((name, start, end))
    return parsed


def simulate_schedule(
    jobs: Sequence[Mapping[str, object]],
    start: datetime,
    end: datetime,
) -> list[JobRun]:
    """Expand ``jobs`` into the runs that start inside ``[start, end)``.

    Returns runs sorted by start time, then job name.

    Raises:
        ScheduleInputError: for malformed jobs or a non-positive window.
        CronParseError: for an invalid cron expression.
    """
    window_start = _aware(start, "start")
    window_end = _aware(end, "end")
    if window_end <= window_start:
        raise ScheduleInputError("end must be after start")
    runs: list[JobRun] = []
    for name, spec, duration in _parse_jobs(jobs):
        cursor = window_start - timedelta(microseconds=1)
        while True:
            fires = next_fire_times(spec, cursor, _PAGE)
            if not fires:
                break
            done = False
            for fire in fires:
                if fire >= window_end:
                    done = True
                    break
                runs.append(JobRun(name, fire, fire + duration))
            if done or fires[-1] >= window_end:
                break
            cursor = fires[-1]
    runs.sort(key=lambda run: (run.start, run.job))
    return runs


def _peak(runs: Sequence[JobRun]) -> ConcurrencyPeak:
    events: list[tuple[datetime, int]] = []
    for run in runs:
        events.append((run.start, 1))
        events.append((run.end, -1))
    # Ends sort before starts at the same instant (-1 < 1), since runs are half-open.
    events.sort(key=lambda event: (event[0], event[1]))
    active = 0
    best = ConcurrencyPeak(0, None)
    for instant, delta in events:
        active += delta
        if active > best.count:
            best = ConcurrencyPeak(active, instant)
    return best


def verify_schedule(
    jobs: Sequence[Mapping[str, object]],
    start: datetime,
    end: datetime,
    windows: Sequence[Mapping[str, object]] = (),
    min_gap_minutes: float = 0,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and check them against ``windows``.

    Args:
        jobs: job mappings, see the module docstring.
        start, end: UTC window to simulate, ``end`` exclusive.
        windows: maintenance windows, see the module docstring.
        min_gap_minutes: required minimum gap between consecutive runs of the
            same job; ``0`` disables the check.

    Raises:
        ScheduleInputError: for malformed jobs, windows or arguments.
        CronParseError: for an invalid cron expression.
    """
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, (int, float)):
        raise ScheduleInputError("min_gap_minutes must be a number")
    if min_gap_minutes < 0:
        raise ScheduleInputError("min_gap_minutes must not be negative")
    parsed_windows = _parse_windows(windows)
    runs = simulate_schedule(jobs, start, end)

    collisions: list[MaintenanceCollision] = []
    for run in runs:
        for window_name, w_start, w_end in parsed_windows:
            if run.start < w_end and w_start < run.end:
                collisions.append(
                    MaintenanceCollision(run.job, run.start, run.end, window_name)
                )

    gaps: list[GapViolation] = []
    if min_gap_minutes > 0:
        last_end: dict[str, datetime] = {}
        for run in runs:
            previous = last_end.get(run.job)
            if previous is not None:
                gap = (run.start - previous).total_seconds() / 60
                if gap < min_gap_minutes:
                    gaps.append(GapViolation(run.job, previous, run.start, gap))
            last_end[run.job] = run.end if previous is None else max(run.end, previous)

    return ScheduleReport(
        runs=tuple(runs),
        peak=_peak(runs),
        collisions=tuple(collisions),
        gap_violations=tuple(gaps),
    )
