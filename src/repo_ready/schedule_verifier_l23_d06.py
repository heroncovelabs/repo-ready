"""Simulate cron jobs over a UTC horizon and verify schedule constraints.

A :class:`ScheduledJob` pairs a cron expression (see
:mod:`repo_ready.cron_parser_l23_d06`) with a run duration and an optional
minimum gap between the end of one run and the start of the next.
:func:`simulate_schedule` expands every job into concrete :class:`JobRun`
intervals whose start falls inside ``[start, end)`` and reports:

* the concurrency peak - the largest number of runs active at one instant,
  when it first occurs and which runs make it up;
* maintenance collisions - runs overlapping a :class:`MaintenanceWindow`;
* minimum-gap violations - consecutive runs of the same job separated by less
  than the job's ``min_gap_minutes`` (overlapping runs count as a negative gap).

All intervals are half-open (``[start, end)``), so a run ending exactly when
another starts, or when a window opens, does not overlap it.  Output ordering
is deterministic: runs sort by ``(start, job name)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from repo_ready.cron_parser_l23_d06 import (
    CronExpression,
    fire_times_between,
    parse_cron,
)


class ScheduleConfigError(ValueError):
    """Raised for malformed jobs, windows or simulation bounds."""


def _utc(moment: datetime, what: str) -> datetime:
    if not isinstance(moment, datetime):
        raise ScheduleConfigError(f"{what} must be a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


@dataclass(frozen=True)
class ScheduledJob:
    """A named cron job with a run duration and optional minimum gap."""

    name: str
    expression: str
    duration_minutes: int = 1
    min_gap_minutes: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ScheduleConfigError("job name must be a non-empty string")
        if not isinstance(self.duration_minutes, int) or self.duration_minutes <= 0:
            raise ScheduleConfigError(f"job {self.name!r}: duration_minutes must be a positive integer")
        if self.min_gap_minutes is not None and (
            not isinstance(self.min_gap_minutes, int) or self.min_gap_minutes < 0
        ):
            raise ScheduleConfigError(f"job {self.name!r}: min_gap_minutes must be a non-negative integer")

    @property
    def cron(self) -> CronExpression:
        return parse_cron(self.expression)


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval during which no job should run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _utc(self.start, f"window {self.name!r} start")
        end = _utc(self.end, f"window {self.name!r} end")
        if end <= start:
            raise ScheduleConfigError(f"window {self.name!r}: end must be after start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


@dataclass(frozen=True, order=True)
class JobRun:
    """One concrete execution of a job."""

    start: datetime
    job: str
    end: datetime

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class ConcurrencyPeak:
    count: int
    at: datetime | None
    runs: tuple[JobRun, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    window: str
    run: JobRun
    overlap_minutes: int


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: JobRun
    following: JobRun
    gap_minutes: int
    required_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[JobRun, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None
    concurrency_exceeded: bool = False

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)

    def to_dict(self) -> dict[str, object]:
        def run_dict(run: JobRun) -> dict[str, str]:
            return {"job": run.job, "start": run.start.isoformat(), "end": run.end.isoformat()}

        return {
            "ok": self.ok,
            "run_count": len(self.runs),
            "peak": {
                "count": self.peak.count,
                "at": self.peak.at.isoformat() if self.peak.at else None,
                "jobs": [run.job for run in self.peak.runs],
            },
            "max_concurrency": self.max_concurrency,
            "concurrency_exceeded": self.concurrency_exceeded,
            "collisions": [
                {"window": c.window, "run": run_dict(c.run), "overlap_minutes": c.overlap_minutes}
                for c in self.collisions
            ],
            "gap_violations": [
                {
                    "job": g.job,
                    "previous": run_dict(g.previous),
                    "following": run_dict(g.following),
                    "gap_minutes": g.gap_minutes,
                    "required_minutes": g.required_minutes,
                }
                for g in self.gap_violations
            ],
        }


def expand_runs(jobs: Iterable[ScheduledJob], start: datetime, end: datetime) -> list[JobRun]:
    """Expand *jobs* into runs starting within ``[start, end)``, sorted."""
    lo, hi = _utc(start, "start"), _utc(end, "end")
    if hi <= lo:
        raise ScheduleConfigError("end must be after start")
    runs: list[JobRun] = []
    for job in jobs:
        duration = timedelta(minutes=job.duration_minutes)
        for moment in fire_times_between(job.cron, lo, hi):
            runs.append(JobRun(start=moment, job=job.name, end=moment + duration))
    runs.sort()
    return runs


def find_concurrency_peak(runs: Sequence[JobRun]) -> ConcurrencyPeak:
    """Return the earliest instant with the most simultaneously active runs."""
    events: list[tuple[datetime, int, int]] = []
    for index, run in enumerate(runs):
        events.append((run.start, 1, index))
        events.append((run.end, 0, index))  # ends sort before starts at the same instant
    events.sort()
    active: set[int] = set()
    best_count, best_at, best_set = 0, None, frozenset()
    for moment, kind, index in events:
        if kind == 1:
            active.add(index)
            if len(active) > best_count:
                best_count, best_at, best_set = len(active), moment, frozenset(active)
        else:
            active.discard(index)
    peak_runs = tuple(sorted((runs[i] for i in best_set), key=lambda r: (r.start, r.job)))
    return ConcurrencyPeak(count=best_count, at=best_at, runs=peak_runs)


def find_maintenance_collisions(
    runs: Sequence[JobRun], windows: Iterable[MaintenanceWindow]
) -> list[MaintenanceCollision]:
    """Return every (window, run) pair whose intervals overlap."""
    collisions: list[MaintenanceCollision] = []
    for window in sorted(windows, key=lambda w: (w.start, w.end, w.name)):
        for run in runs:
            if run.overlaps(window.start, window.end):
                overlap = min(run.end, window.end) - max(run.start, window.start)
                collisions.append(
                    MaintenanceCollision(
                        window=window.name,
                        run=run,
                        overlap_minutes=int(overlap.total_seconds() // 60),
                    )
                )
    return collisions


def find_gap_violations(jobs: Iterable[ScheduledJob], runs: Sequence[JobRun]) -> list[GapViolation]:
    """Return consecutive same-job runs closer than the job's minimum gap."""
    violations: list[GapViolation] = []
    for job in sorted(jobs, key=lambda j: j.name):
        if job.min_gap_minutes is None:
            continue
        own = [run for run in runs if run.job == job.name]
        for previous, following in zip(own, own[1:]):
            gap = int((following.start - previous.end).total_seconds() // 60)
            if gap < job.min_gap_minutes:
                violations.append(
                    GapViolation(
                        job=job.name,
                        previous=previous,
                        following=following,
                        gap_minutes=gap,
                        required_minutes=job.min_gap_minutes,
                    )
                )
    return violations


def simulate_schedule(
    jobs: Sequence[ScheduledJob],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate *jobs* over ``[start, end)`` and check every constraint."""
    names = [job.name for job in jobs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ScheduleConfigError(f"duplicate job names: {', '.join(duplicates)}")
    if max_concurrency is not None and (not isinstance(max_concurrency, int) or max_concurrency < 1):
        raise ScheduleConfigError("max_concurrency must be a positive integer")
    runs = expand_runs(jobs, start, end)
    peak = find_concurrency_peak(runs)
    return ScheduleReport(
        runs=tuple(runs),
        peak=peak,
        collisions=tuple(find_maintenance_collisions(runs, list(windows))),
        gap_violations=tuple(find_gap_violations(jobs, runs)),
        max_concurrency=max_concurrency,
        concurrency_exceeded=max_concurrency is not None and peak.count > max_concurrency,
    )
