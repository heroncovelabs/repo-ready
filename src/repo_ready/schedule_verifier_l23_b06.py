"""Multi-job cron overlap simulator and maintenance-window conflict verifier.

Each job fires at the minutes given by its cron schedule and runs for a fixed
whole number of minutes. Runs are half-open intervals ``[start, end)``.

The simulation over a horizon ``[start, end)`` reports:

* concurrency peak: the largest number of runs active at the same instant and
  the first instant it is reached (a run ending exactly when another starts
  does not overlap it);
* maintenance-window collisions: runs whose interval overlaps a window;
* minimum-gap violations: consecutive runs of the same job where the idle time
  between the end of one run and the start of the next is below ``min_gap_minutes``.

All datetimes are UTC; naive datetimes are treated as UTC.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from repo_ready.cron_parser_l23_b06 import CronSchedule, iter_fire_times

UTC = _dt.timezone.utc


class ScheduleVerifierError(ValueError):
    """Raised for invalid jobs, windows, horizons or gap settings."""


def _utc(value: _dt.datetime, name: str) -> _dt.datetime:
    if not isinstance(value, _dt.datetime):
        raise ScheduleVerifierError(f"{name} must be a datetime")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@dataclass(frozen=True)
class Job:
    name: str
    schedule: CronSchedule
    duration_minutes: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ScheduleVerifierError("job name must be a non-empty string")
        if not isinstance(self.schedule, CronSchedule):
            raise ScheduleVerifierError(f"job {self.name!r}: schedule must be a CronSchedule")
        if isinstance(self.duration_minutes, bool) or not isinstance(self.duration_minutes, int):
            raise ScheduleVerifierError(f"job {self.name!r}: duration must be an int")
        if self.duration_minutes < 1:
            raise ScheduleVerifierError(f"job {self.name!r}: duration must be >= 1 minute")


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: _dt.datetime
    end: _dt.datetime

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ScheduleVerifierError("window name must be a non-empty string")
        start = _utc(self.start, "window start")
        end = _utc(self.end, "window end")
        if end <= start:
            raise ScheduleVerifierError(f"window {self.name!r}: end must be after start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


@dataclass(frozen=True)
class Run:
    job: str
    start: _dt.datetime
    end: _dt.datetime


@dataclass(frozen=True)
class WindowCollision:
    job: str
    window: str
    run_start: _dt.datetime
    run_end: _dt.datetime


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_end: _dt.datetime
    next_start: _dt.datetime
    gap_minutes: int


@dataclass(frozen=True)
class SimulationReport:
    horizon_start: _dt.datetime
    horizon_end: _dt.datetime
    runs: tuple[Run, ...]
    peak_concurrency: int
    peak_time: Optional[_dt.datetime]
    collisions: tuple[WindowCollision, ...] = field(default_factory=tuple)
    gap_violations: tuple[GapViolation, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.collisions and not self.gap_violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_start": self.horizon_start.isoformat(),
            "horizon_end": self.horizon_end.isoformat(),
            "run_count": len(self.runs),
            "peak_concurrency": self.peak_concurrency,
            "peak_time": self.peak_time.isoformat() if self.peak_time else None,
            "collisions": [
                {
                    "job": c.job,
                    "window": c.window,
                    "run_start": c.run_start.isoformat(),
                    "run_end": c.run_end.isoformat(),
                }
                for c in self.collisions
            ],
            "gap_violations": [
                {
                    "job": g.job,
                    "previous_end": g.previous_end.isoformat(),
                    "next_start": g.next_start.isoformat(),
                    "gap_minutes": g.gap_minutes,
                }
                for g in self.gap_violations
            ],
            "ok": self.ok,
        }


def _collect_runs(job: Job, start: _dt.datetime, end: _dt.datetime) -> list[Run]:
    runs: list[Run] = []
    # Fire times are strictly after ``after``; step back one minute so a fire
    # time exactly at the horizon start is included, then filter precisely.
    after = start - _dt.timedelta(minutes=1)
    for moment in iter_fire_times(job.schedule, after, until=end):
        if moment < start or moment >= end:
            continue
        runs.append(Run(job.name, moment, moment + _dt.timedelta(minutes=job.duration_minutes)))
    return runs


def _peak(runs: Sequence[Run]) -> tuple[int, Optional[_dt.datetime]]:
    events: list[tuple[_dt.datetime, int]] = []
    for run in runs:
        events.append((run.start, 1))
        events.append((run.end, -1))
    # Ends (-1) sort before starts (+1) at the same instant: half-open intervals.
    events.sort(key=lambda e: (e[0], e[1]))
    active = 0
    peak = 0
    peak_time: Optional[_dt.datetime] = None
    for when, delta in events:
        active += delta
        if delta > 0 and active > peak:
            peak = active
            peak_time = when
    return peak, peak_time


def simulate(
    jobs: Sequence[Job],
    horizon_start: _dt.datetime,
    horizon_end: _dt.datetime,
    windows: Sequence[MaintenanceWindow] = (),
    min_gap_minutes: int = 0,
) -> SimulationReport:
    """Simulate job runs starting in ``[horizon_start, horizon_end)``.

    Raises ScheduleVerifierError for empty or duplicate job names, an empty
    horizon, or a negative minimum gap.
    """
    start = _utc(horizon_start, "horizon_start")
    end = _utc(horizon_end, "horizon_end")
    if end <= start:
        raise ScheduleVerifierError("horizon_end must be after horizon_start")
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, int):
        raise ScheduleVerifierError("min_gap_minutes must be an int")
    if min_gap_minutes < 0:
        raise ScheduleVerifierError("min_gap_minutes must be >= 0")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ScheduleVerifierError("job names must be unique")
    window_names = [w.name for w in windows]
    if len(set(window_names)) != len(window_names):
        raise ScheduleVerifierError("window names must be unique")

    runs: list[Run] = []
    for job in jobs:
        runs.extend(_collect_runs(job, start, end))
    runs.sort(key=lambda r: (r.start, r.job))

    peak, peak_time = _peak(runs)

    collisions: list[WindowCollision] = []
    for run in runs:
        for window in windows:
            if run.start < window.end and window.start < run.end:
                collisions.append(WindowCollision(run.job, window.name, run.start, run.end))

    gaps: list[GapViolation] = []
    for job in jobs:
        job_runs = [r for r in runs if r.job == job.name]
        for previous, nxt in zip(job_runs, job_runs[1:]):
            idle = int((nxt.start - previous.end).total_seconds() // 60)
            if idle < min_gap_minutes:
                gaps.append(GapViolation(job.name, previous.end, nxt.start, idle))

    return SimulationReport(
        horizon_start=start,
        horizon_end=end,
        runs=tuple(runs),
        peak_concurrency=peak,
        peak_time=peak_time,
        collisions=tuple(collisions),
        gap_violations=tuple(gaps),
    )
