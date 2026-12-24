"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

Given cron jobs (expression plus run duration) and a simulation horizon, the
simulator expands every run starting in ``[start, end)`` and reports:

* the concurrency peak: the largest number of runs active at one instant,
  when it first occurs and which runs are active then; optionally every
  instant that exceeds ``max_concurrency``;
* maintenance-window collisions: runs whose ``[start, end)`` interval
  overlaps a window's ``[start, end)`` interval;
* minimum-gap violations: consecutive runs of the same job where the idle
  time between one run's end and the next run's start is below the job's
  ``min_gap_minutes`` (or the simulation-wide default).

Intervals are half-open, so a run ending exactly when another starts (or when
a window opens) does not overlap it.  All times are UTC; naive datetimes are
taken as UTC.  Output ordering is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_b06 import (
    CronExpression,
    iter_fire_times,
    parse_cron,
    to_utc,
)


@dataclass(frozen=True)
class Job:
    name: str
    cron: CronExpression
    duration_minutes: int
    min_gap_minutes: int | None = None

    @classmethod
    def create(
        cls,
        name: str,
        expression: str | CronExpression,
        duration_minutes: int,
        min_gap_minutes: int | None = None,
    ) -> Job:
        if not isinstance(name, str) or not name:
            raise ValueError("job name must be a non-empty string")
        if not _is_int(duration_minutes) or duration_minutes <= 0:
            raise ValueError(f"job {name!r}: duration_minutes must be a positive integer")
        if min_gap_minutes is not None and (not _is_int(min_gap_minutes) or min_gap_minutes < 0):
            raise ValueError(f"job {name!r}: min_gap_minutes must be a non-negative integer")
        cron = parse_cron(expression) if isinstance(expression, str) else expression
        return cls(name, cron, duration_minutes, min_gap_minutes)


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime

    @classmethod
    def create(cls, name: str, start: datetime, end: datetime) -> MaintenanceWindow:
        start, end = to_utc(start), to_utc(end)
        if end <= start:
            raise ValueError(f"maintenance window {name!r}: end must be after start")
        return cls(name, start, end)


@dataclass(frozen=True, order=True)
class Run:
    start: datetime
    end: datetime
    job: str

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class Collision:
    job: str
    run_start: datetime
    run_end: datetime
    window: str
    overlap_minutes: int


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_start: datetime
    previous_end: datetime
    next_start: datetime
    gap_minutes: int  # negative when runs of the same job overlap
    required_minutes: int


@dataclass(frozen=True)
class ConcurrencyPeak:
    level: int
    at: datetime | None
    until: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class SimulationReport:
    start: datetime
    end: datetime
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    over_limit: tuple[ConcurrencyPeak, ...]
    collisions: tuple[Collision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def ok(self) -> bool:
        return not (self.over_limit or self.collisions or self.gap_violations)

    def to_dict(self) -> dict:
        def iso(value: datetime | None) -> str | None:
            return value.isoformat() if value is not None else None

        def peak_dict(peak: ConcurrencyPeak) -> dict:
            return {"level": peak.level, "at": iso(peak.at), "until": iso(peak.until), "jobs": list(peak.jobs)}

        return {
            "ok": self.ok,
            "start": iso(self.start),
            "end": iso(self.end),
            "run_count": len(self.runs),
            "max_concurrency": self.max_concurrency,
            "peak": peak_dict(self.peak),
            "over_limit": [peak_dict(p) for p in self.over_limit],
            "collisions": [
                {
                    "job": c.job,
                    "run_start": iso(c.run_start),
                    "run_end": iso(c.run_end),
                    "window": c.window,
                    "overlap_minutes": c.overlap_minutes,
                }
                for c in self.collisions
            ],
            "gap_violations": [
                {
                    "job": g.job,
                    "previous_start": iso(g.previous_start),
                    "previous_end": iso(g.previous_end),
                    "next_start": iso(g.next_start),
                    "gap_minutes": g.gap_minutes,
                    "required_minutes": g.required_minutes,
                }
                for g in self.gap_violations
            ],
        }


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _minutes(delta: timedelta) -> int:
    return int(delta.total_seconds() // 60)


def expand_runs(jobs: Sequence[Job], start: datetime, end: datetime) -> list[Run]:
    """Return every run of ``jobs`` starting in ``[start, end)``, sorted."""
    start, end = to_utc(start), to_utc(end)
    runs: list[Run] = []
    for job in jobs:
        duration = timedelta(minutes=job.duration_minutes)
        for moment in iter_fire_times(job.cron, start, inclusive=True):
            if moment >= end:
                break
            runs.append(Run(moment, moment + duration, job.name))
    runs.sort()
    return runs


def _concurrency(runs: Sequence[Run], limit: int | None) -> tuple[ConcurrencyPeak, list[ConcurrencyPeak]]:
    # Ends sort before starts at the same instant (half-open intervals).
    events = sorted([(r.start, 1, r) for r in runs] + [(r.end, 0, r) for r in runs], key=lambda e: (e[0], e[1], e[2]))
    active: dict[Run, None] = {}
    peak = ConcurrencyPeak(0, None, None, ())
    over: list[ConcurrencyPeak] = []
    index = 0
    while index < len(events):
        instant = events[index][0]
        while index < len(events) and events[index][0] == instant:
            _, kind, run = events[index]
            if kind:
                active[run] = None
            else:
                active.pop(run, None)
            index += 1
        until = events[index][0] if index < len(events) else None
        level = len(active)
        jobs = tuple(sorted(r.job for r in active))
        if level > peak.level:
            peak = ConcurrencyPeak(level, instant, until, jobs)
        if limit is not None and level > limit:
            if over and over[-1].until == instant and over[-1].jobs == jobs:
                over[-1] = ConcurrencyPeak(level, over[-1].at, until, jobs)
            else:
                over.append(ConcurrencyPeak(level, instant, until, jobs))
    return peak, over


def simulate(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    min_gap_minutes: int = 0,
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify the schedule."""
    jobs = list(jobs)
    windows = sorted(windows, key=lambda w: (w.start, w.end, w.name))
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    if not _is_int(min_gap_minutes) or min_gap_minutes < 0:
        raise ValueError("min_gap_minutes must be a non-negative integer")
    if max_concurrency is not None and (not _is_int(max_concurrency) or max_concurrency < 1):
        raise ValueError("max_concurrency must be a positive integer")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs = expand_runs(jobs, start, end)
    peak, over = _concurrency(runs, max_concurrency)

    collisions = [
        Collision(
            run.job,
            run.start,
            run.end,
            window.name,
            _minutes(min(run.end, window.end) - max(run.start, window.start)),
        )
        for run in runs
        for window in windows
        if run.overlaps(window.start, window.end)
    ]

    violations: list[GapViolation] = []
    for job in jobs:
        required = job.min_gap_minutes if job.min_gap_minutes is not None else min_gap_minutes
        own = [run for run in runs if run.job == job.name]
        for previous, following in zip(own, own[1:]):
            gap = _minutes(following.start - previous.end)
            if gap < required or following.start < previous.end:
                violations.append(
                    GapViolation(job.name, previous.start, previous.end, following.start, gap, required)
                )
    violations.sort(key=lambda v: (v.next_start, v.job))

    return SimulationReport(
        start=start,
        end=end,
        runs=tuple(runs),
        peak=peak,
        over_limit=tuple(over),
        collisions=tuple(collisions),
        gap_violations=tuple(violations),
        max_concurrency=max_concurrency,
    )
