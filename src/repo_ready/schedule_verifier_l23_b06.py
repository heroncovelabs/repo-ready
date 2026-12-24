"""Multi-job cron schedule simulator and conflict verifier.

``simulate_schedule`` expands every :class:`JobSpec` into concrete runs whose
start falls inside the half-open simulation period ``[start, end)``.  Each run
occupies ``[fire_time, fire_time + duration)``.  The report lists:

- the concurrency peak: the highest number of simultaneously active runs and
  every span during which that peak holds;
- maintenance collisions: runs overlapping a half-open
  :class:`MaintenanceWindow`;
- minimum-gap violations: consecutive runs of the same job where the time
  from the end of one run to the start of the next is below ``min_gap``
  (with the default of zero, this flags a job overlapping itself).

A report is ``ok`` when there are no collisions, no gap violations and, if
``max_concurrency`` is given, the peak does not exceed it.
"""

from __future__ import annotations

import datetime as _datetime
from dataclasses import dataclass, field
from typing import Any, Iterable

from repo_ready.cron_parser_l23_b06 import CronExpression, iter_fire_times, parse_cron

__all__ = [
    "ConcurrencyPeak",
    "GapViolation",
    "JobSpec",
    "MaintenanceCollision",
    "MaintenanceWindow",
    "Run",
    "ScheduleReport",
    "simulate_schedule",
]


@dataclass(frozen=True)
class JobSpec:
    name: str
    schedule: CronExpression | str
    duration: _datetime.timedelta

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("job name must not be empty")
        if self.duration <= _datetime.timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")
        if isinstance(self.schedule, str):
            object.__setattr__(self, "schedule", parse_cron(self.schedule))


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: _datetime.datetime
    end: _datetime.datetime

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"maintenance window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class Run:
    job: str
    start: _datetime.datetime
    end: _datetime.datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    start: _datetime.datetime
    end: _datetime.datetime
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: Run
    window: str
    overlap_start: _datetime.datetime
    overlap_end: _datetime.datetime


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: Run
    following: Run
    gap: _datetime.timedelta


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak_concurrency: int
    peaks: tuple[ConcurrencyPeak, ...]
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = field(default=None)

    @property
    def ok(self) -> bool:
        over_limit = (
            self.max_concurrency is not None
            and self.peak_concurrency > self.max_concurrency
        )
        return not (self.collisions or self.gap_violations or over_limit)

    def to_dict(self) -> dict[str, Any]:
        def run_dict(run: Run) -> dict[str, str]:
            return {"job": run.job, "start": run.start.isoformat(), "end": run.end.isoformat()}

        return {
            "ok": self.ok,
            "run_count": len(self.runs),
            "peak_concurrency": self.peak_concurrency,
            "max_concurrency": self.max_concurrency,
            "peaks": [
                {"start": p.start.isoformat(), "end": p.end.isoformat(), "jobs": list(p.jobs)}
                for p in self.peaks
            ],
            "collisions": [
                {
                    "run": run_dict(c.run),
                    "window": c.window,
                    "overlap_start": c.overlap_start.isoformat(),
                    "overlap_end": c.overlap_end.isoformat(),
                }
                for c in self.collisions
            ],
            "gap_violations": [
                {
                    "job": v.job,
                    "previous": run_dict(v.previous),
                    "following": run_dict(v.following),
                    "gap_seconds": v.gap.total_seconds(),
                }
                for v in self.gap_violations
            ],
        }


def simulate_schedule(
    jobs: Iterable[JobSpec],
    start: _datetime.datetime,
    end: _datetime.datetime,
    *,
    maintenance_windows: Iterable[MaintenanceWindow] = (),
    min_gap: _datetime.timedelta = _datetime.timedelta(0),
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and report conflicts."""
    if end <= start:
        raise ValueError("simulation end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    jobs = list(jobs)
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs_by_job = {job.name: _expand_runs(job, start, end) for job in jobs}
    runs = tuple(
        sorted(
            (run for job_runs in runs_by_job.values() for run in job_runs),
            key=lambda run: (run.start, run.job),
        )
    )
    peak, peaks = _concurrency_peaks(runs)
    return ScheduleReport(
        runs=runs,
        peak_concurrency=peak,
        peaks=peaks,
        collisions=_maintenance_collisions(runs, list(maintenance_windows)),
        gap_violations=_gap_violations(runs_by_job, min_gap),
        max_concurrency=max_concurrency,
    )


def _expand_runs(
    job: JobSpec, start: _datetime.datetime, end: _datetime.datetime
) -> list[Run]:
    runs = []
    for fire_time in iter_fire_times(job.schedule, start, inclusive=True):
        if fire_time >= end:
            break
        runs.append(Run(job.name, fire_time, fire_time + job.duration))
    return runs


def _concurrency_peaks(runs: tuple[Run, ...]) -> tuple[int, tuple[ConcurrencyPeak, ...]]:
    # Ends sort before starts at the same instant: intervals are half-open.
    events = sorted(
        [(run.end, 0, index) for index, run in enumerate(runs)]
        + [(run.start, 1, index) for index, run in enumerate(runs)]
    )
    active: set[int] = set()
    segments: list[tuple[_datetime.datetime, _datetime.datetime, frozenset[int]]] = []
    for position, (moment, kind, index) in enumerate(events):
        if kind == 0:
            active.discard(index)
        else:
            active.add(index)
        next_moment = events[position + 1][0] if position + 1 < len(events) else None
        if active and next_moment is not None and next_moment > moment:
            segments.append((moment, next_moment, frozenset(active)))

    peak = max((len(members) for _, _, members in segments), default=0)
    peaks: list[ConcurrencyPeak] = []
    previous_members: frozenset[int] | None = None
    for seg_start, seg_end, members in segments:
        if len(members) != peak:
            previous_members = None
            continue
        if members == previous_members and peaks[-1].end == seg_start:
            peaks[-1] = ConcurrencyPeak(peaks[-1].start, seg_end, peaks[-1].jobs)
        else:
            jobs = tuple(sorted(runs[index].job for index in members))
            peaks.append(ConcurrencyPeak(seg_start, seg_end, jobs))
        previous_members = members
    return peak, tuple(peaks)


def _maintenance_collisions(
    runs: tuple[Run, ...], windows: list[MaintenanceWindow]
) -> tuple[MaintenanceCollision, ...]:
    collisions = []
    for run in runs:
        for window in windows:
            overlap_start = max(run.start, window.start)
            overlap_end = min(run.end, window.end)
            if overlap_start < overlap_end:
                collisions.append(
                    MaintenanceCollision(run, window.name, overlap_start, overlap_end)
                )
    return tuple(collisions)


def _gap_violations(
    runs_by_job: dict[str, list[Run]], min_gap: _datetime.timedelta
) -> tuple[GapViolation, ...]:
    violations = []
    for job, job_runs in runs_by_job.items():
        for previous, following in zip(job_runs, job_runs[1:]):
            gap = following.start - previous.end
            if gap < min_gap:
                violations.append(GapViolation(job, previous, following, gap))
    violations.sort(key=lambda v: (v.following.start, v.job))
    return tuple(violations)
