"""Simulate overlapping cron jobs and check them against maintenance windows.

Pure standard library.  Each job is a mapping with:

- ``name``: non-empty string, required and unique across jobs;
- ``expression``: a 5-field cron expression, required;
- ``duration_minutes``: whole minutes a run occupies, optional, default 1;
- ``min_gap_minutes``: minimum minutes between consecutive run starts of this
  job, optional, default 0 (no requirement).

Maintenance windows are mappings with ``name``, ``start`` and ``end`` (aware or
naive UTC datetimes, ``start < end``).  :func:`simulate_schedule` fires every
job inside ``[start, end)`` and returns a :class:`ScheduleReport` with:

- ``runs``: every run as a :class:`JobRun`, sorted by start then name;
- ``peak_concurrency`` and ``peak_time``: the largest number of runs active at
  once and the first instant that count is reached (``0`` and ``None`` when
  there are no runs).  A run is active on ``[start, start + duration)``, so a
  run ending exactly when another starts does not overlap it;
- ``window_collisions``: runs whose active interval overlaps a window;
- ``gap_violations``: consecutive starts of one job closer than its
  ``min_gap_minutes``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_c06 import (
    as_utc_datetime,
    iter_fire_times,
    parse_cron,
)

__all__ = [
    "JobRun",
    "MaintenanceWindow",
    "ScheduleReport",
    "WindowCollision",
    "GapViolation",
    "simulate_schedule",
]


@dataclass(frozen=True)
class JobRun:
    """One fire of a job; ``end`` is exclusive."""

    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class WindowCollision:
    run: JobRun
    window: str


@dataclass(frozen=True)
class GapViolation:
    job: str
    first: datetime
    second: datetime
    gap_minutes: int
    min_gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[JobRun, ...]
    peak_concurrency: int
    peak_time: datetime | None
    window_collisions: tuple[WindowCollision, ...] = ()
    gap_violations: tuple[GapViolation, ...] = field(default=())


def _require_mapping(value: object, what: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping, got {type(value).__name__}")
    return value


def _name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _minutes(value: object, what: str, default: int, minimum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{what} must be at least {minimum}, got {value}")
    return value


def _datetime(value: object, what: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{what} must be a datetime, got {value!r}")
    return as_utc_datetime(value)


def _parse_jobs(jobs: Iterable[Mapping]) -> list[tuple[str, object, int, int]]:
    parsed = []
    seen: set[str] = set()
    for index, raw in enumerate(jobs):
        job = _require_mapping(raw, f"job #{index}")
        name = _name(job.get("name"), f"job #{index} name")
        if name in seen:
            raise ValueError(f"duplicate job name {name!r}")
        seen.add(name)
        expression = job.get("expression")
        schedule = parse_cron(expression)
        duration = _minutes(job.get("duration_minutes"), f"{name} duration_minutes", 1, 1)
        gap = _minutes(job.get("min_gap_minutes"), f"{name} min_gap_minutes", 0, 0)
        parsed.append((name, schedule, duration, gap))
    return parsed


def _parse_windows(windows: Iterable[Mapping]) -> list[MaintenanceWindow]:
    result = []
    for index, raw in enumerate(windows):
        window = _require_mapping(raw, f"window #{index}")
        name = _name(window.get("name"), f"window #{index} name")
        start = _datetime(window.get("start"), f"{name} start")
        end = _datetime(window.get("end"), f"{name} end")
        if start >= end:
            raise ValueError(f"window {name!r} must have start before end")
        result.append(MaintenanceWindow(name, start, end))
    return result


def simulate_schedule(
    jobs: Iterable[Mapping],
    start: datetime,
    end: datetime,
    maintenance_windows: Iterable[Mapping] = (),
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and report overlaps and violations."""
    origin = _datetime(start, "start")
    horizon = _datetime(end, "end")
    if origin >= horizon:
        raise ValueError("end must be after start")
    parsed = _parse_jobs(jobs)
    windows = _parse_windows(maintenance_windows)

    runs: list[JobRun] = []
    gaps: list[GapViolation] = []
    for name, schedule, duration, min_gap in parsed:
        previous: datetime | None = None
        for fire in iter_fire_times(schedule, origin - timedelta(microseconds=1)):
            if fire >= horizon:
                break
            runs.append(JobRun(name, fire, fire + timedelta(minutes=duration)))
            if previous is not None and min_gap:
                gap = int((fire - previous).total_seconds() // 60)
                if gap < min_gap:
                    gaps.append(GapViolation(name, previous, fire, gap, min_gap))
            previous = fire

    runs.sort(key=lambda run: (run.start, run.job))

    peak, peak_time = _peak(runs)

    collisions = tuple(
        WindowCollision(run, window.name)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    )
    return ScheduleReport(
        runs=tuple(runs),
        peak_concurrency=peak,
        peak_time=peak_time,
        window_collisions=collisions,
        gap_violations=tuple(gaps),
    )


def _peak(runs: list[JobRun]) -> tuple[int, datetime | None]:
    events: list[tuple[datetime, int]] = []
    for run in runs:
        events.append((run.start, 1))
        events.append((run.end, -1))
    # Ends sort before starts at the same instant, so back-to-back runs do not overlap.
    events.sort(key=lambda event: (event[0], event[1]))
    active = 0
    peak = 0
    peak_time: datetime | None = None
    for instant, delta in events:
        active += delta
        if delta > 0 and active > peak:
            peak = active
            peak_time = instant
    return peak, peak_time
