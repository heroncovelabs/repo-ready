"""Simulate overlapping cron jobs and check them against maintenance windows.

Pure standard library.  :func:`verify_schedule` takes job mappings and
maintenance-window mappings and simulates every job's fire times inside
``[window_start, window_end)`` (UTC, naive or aware):

Job mapping keys:

- ``name``: non-empty string, required and unique;
- ``cron``: 5-field cron expression, required;
- ``duration_minutes``: integer >= 1, optional (default 1); a run occupies
  ``[fire, fire + duration)``;
- ``min_gap_minutes``: integer >= 0, optional (default 0); two consecutive
  starts of the same job closer than this are a gap violation.

Maintenance-window mapping keys: ``name`` (non-empty string), ``start`` and
``end`` (datetimes, ``end > start``).

The report contains the concurrency peak (maximum number of simultaneously
running jobs and the first instant it occurs), every maintenance collision
(a run overlapping a window) and every minimum-gap violation.
Malformed input raises :class:`ScheduleVerificationError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_b06 import CronParseError, next_fire_times, parse_cron

__all__ = [
    "Collision",
    "GapViolation",
    "MaintenanceWindow",
    "Peak",
    "ScheduleReport",
    "ScheduleVerificationError",
    "verify_schedule",
]

#: Upper bound on simulated runs, guarding against huge windows.
MAX_RUNS = 100_000


class ScheduleVerificationError(ValueError):
    """Raised for malformed jobs, windows or simulation parameters."""


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Run:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Peak:
    concurrency: int
    at: datetime | None


@dataclass(frozen=True)
class Collision:
    job: str
    window: str
    run_start: datetime
    run_end: datetime


@dataclass(frozen=True)
class GapViolation:
    job: str
    first: datetime
    second: datetime
    gap_minutes: int
    min_gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak: Peak
    collisions: tuple[Collision, ...] = field(default_factory=tuple)
    gap_violations: tuple[GapViolation, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.collisions and not self.gap_violations


def _naive_utc(value: object, what: str) -> datetime:
    if not isinstance(value, datetime):
        raise ScheduleVerificationError(f"{what} must be a datetime, got {value!r}")
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _int_field(job: Mapping[str, object], key: str, default: int, minimum: int) -> int:
    value = job.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScheduleVerificationError(f"job {job.get('name')!r}: {key} must be an int")
    if value < minimum:
        raise ScheduleVerificationError(
            f"job {job.get('name')!r}: {key} must be >= {minimum}, got {value}"
        )
    return value


def _parse_jobs(jobs: Iterable[Mapping[str, object]]) -> list[tuple[str, str, int, int]]:
    parsed = []
    seen: set[str] = set()
    for job in jobs:
        if not isinstance(job, Mapping):
            raise ScheduleVerificationError(f"job must be a mapping, got {job!r}")
        name = job.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ScheduleVerificationError(f"job name must be a non-empty string, got {name!r}")
        if name in seen:
            raise ScheduleVerificationError(f"duplicate job name {name!r}")
        seen.add(name)
        cron = job.get("cron")
        if not isinstance(cron, str):
            raise ScheduleVerificationError(f"job {name!r}: cron must be a string")
        try:
            parse_cron(cron)
        except CronParseError as exc:
            raise ScheduleVerificationError(f"job {name!r}: {exc}") from exc
        duration = _int_field(job, "duration_minutes", 1, 1)
        gap = _int_field(job, "min_gap_minutes", 0, 0)
        parsed.append((name, cron, duration, gap))
    return parsed


def _parse_windows(windows: Iterable[Mapping[str, object]]) -> list[MaintenanceWindow]:
    parsed = []
    for window in windows:
        if not isinstance(window, Mapping):
            raise ScheduleVerificationError(f"window must be a mapping, got {window!r}")
        name = window.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ScheduleVerificationError(f"window name must be a non-empty string, got {name!r}")
        start = _naive_utc(window.get("start"), f"window {name!r} start")
        end = _naive_utc(window.get("end"), f"window {name!r} end")
        if end <= start:
            raise ScheduleVerificationError(f"window {name!r}: end must be after start")
        parsed.append(MaintenanceWindow(name, start, end))
    return parsed


def verify_schedule(
    jobs: Iterable[Mapping[str, object]],
    windows: Iterable[Mapping[str, object]],
    window_start: datetime,
    window_end: datetime,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[window_start, window_end)`` and check ``windows``.

    Runs are half-open intervals.  Two runs that merely touch (one ends when the
    other starts) do not overlap, so they do not raise the concurrency peak.
    """
    start = _naive_utc(window_start, "window_start")
    end = _naive_utc(window_end, "window_end")
    if end <= start:
        raise ScheduleVerificationError("window_end must be after window_start")
    job_specs = _parse_jobs(jobs)
    maintenance = _parse_windows(windows)

    runs: list[Run] = []
    gap_violations: list[GapViolation] = []
    for name, cron, duration, min_gap in job_specs:
        fires: list[datetime] = []
        cursor = start - timedelta(minutes=1)
        while True:
            try:
                batch = next_fire_times(cron, cursor, 1)[0]
            except CronParseError as exc:
                raise ScheduleVerificationError(f"job {name!r}: {exc}") from exc
            if batch >= end:
                break
            fires.append(batch)
            if len(fires) > MAX_RUNS:
                raise ScheduleVerificationError(f"job {name!r}: more than {MAX_RUNS} runs")
            cursor = batch
        for fire in fires:
            runs.append(Run(name, fire, fire + timedelta(minutes=duration)))
        for first, second in zip(fires, fires[1:]):
            gap = int((second - first).total_seconds() // 60)
            if gap < min_gap:
                gap_violations.append(GapViolation(name, first, second, gap, min_gap))

    runs.sort(key=lambda r: (r.start, r.job))

    events: list[tuple[datetime, int]] = []
    for run in runs:
        events.append((run.start, 1))
        events.append((run.end, -1))
    # Ends (-1) sort before starts (+1) at the same instant: touching runs don't overlap.
    events.sort(key=lambda e: (e[0], e[1]))
    active = 0
    peak_count = 0
    peak_at: datetime | None = None
    for at, delta in events:
        active += delta
        if delta > 0 and active > peak_count:
            peak_count = active
            peak_at = at

    collisions: list[Collision] = []
    for run in runs:
        for window in maintenance:
            if run.start < window.end and window.start < run.end:
                collisions.append(Collision(run.job, window.name, run.start, run.end))

    return ScheduleReport(
        runs=tuple(runs),
        peak=Peak(peak_count, peak_at),
        collisions=tuple(collisions),
        gap_violations=tuple(gap_violations),
    )
