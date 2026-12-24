"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

Each :class:`Job` pairs a cron expression (see
:mod:`repo_ready.cron_parser_l23_b06`) with a run duration.  :func:`simulate`
expands every job into concrete :class:`Run` intervals whose start times fall
in a half-open UTC horizon ``[start, end)``.  :func:`verify_schedule` then
reports:

* **concurrency peaks** - the maximum number of simultaneously running jobs
  and every maximal interval at which that maximum holds, plus every interval
  that exceeds an optional ``max_concurrency`` limit;
* **maintenance collisions** - runs that overlap a :class:`MaintenanceWindow`;
* **minimum-gap violations** - consecutive runs of the same job where the
  idle time between one run's end and the next run's start is shorter than
  the job's ``min_gap`` (or the global ``min_gap``).  Self-overlapping runs
  have a negative gap and always violate a configured gap.

All intervals are half-open: a run ending at 02:00 does not overlap a window
or run starting at 02:00.  Results are sorted deterministically.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_b06 import (
    CronExpression,
    _to_utc,
    iter_fire_times,
    parse_cron,
)

__all__ = [
    "ConcurrencyInterval",
    "GapViolation",
    "Job",
    "MaintenanceCollision",
    "MaintenanceWindow",
    "Run",
    "ScheduleError",
    "ScheduleReport",
    "concurrency_profile",
    "find_gap_violations",
    "find_maintenance_collisions",
    "simulate",
    "verify_schedule",
]

DEFAULT_MAX_RUNS = 100_000


class ScheduleError(ValueError):
    """Raised for malformed jobs, windows or simulation bounds."""


@dataclass(frozen=True)
class Job:
    """A named recurring job: cron expression, run duration, optional min gap."""

    name: str
    expression: str
    duration: timedelta
    min_gap: timedelta | None = None
    cron: CronExpression = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ScheduleError("job name must be a non-empty string")
        if not isinstance(self.duration, timedelta) or self.duration <= timedelta(0):
            raise ScheduleError(f"job {self.name!r}: duration must be a positive timedelta")
        if self.min_gap is not None and (
            not isinstance(self.min_gap, timedelta) or self.min_gap < timedelta(0)
        ):
            raise ScheduleError(f"job {self.name!r}: min_gap must be a non-negative timedelta")
        object.__setattr__(self, "cron", parse_cron(self.expression))


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval ``[start, end)`` during which jobs must not run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start, end = _to_utc(self.start), _to_utc(self.end)
        if end <= start:
            raise ScheduleError(f"maintenance window {self.name!r}: end must be after start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


@dataclass(frozen=True, order=True)
class Run:
    """One concrete execution of a job."""

    start: datetime
    end: datetime
    job: str

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class ConcurrencyInterval:
    """A maximal interval during which ``count`` runs are active."""

    start: datetime
    end: datetime
    count: int
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    window: str
    run: Run
    overlap_start: datetime
    overlap_end: datetime

    @property
    def overlap(self) -> timedelta:
        return self.overlap_end - self.overlap_start


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: Run
    following: Run
    gap: timedelta
    required: timedelta


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak_concurrency: int
    peaks: tuple[ConcurrencyInterval, ...]
    concurrency_violations: tuple[ConcurrencyInterval, ...]
    maintenance_collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def ok(self) -> bool:
        return not (
            self.concurrency_violations or self.maintenance_collisions or self.gap_violations
        )


def _check_jobs(jobs: Sequence[Job]) -> None:
    seen: set[str] = set()
    for job in jobs:
        if not isinstance(job, Job):
            raise ScheduleError(f"expected Job, got {type(job).__name__}")
        if job.name in seen:
            raise ScheduleError(f"duplicate job name {job.name!r}")
        seen.add(job.name)


def simulate(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    *,
    max_runs: int = DEFAULT_MAX_RUNS,
) -> tuple[Run, ...]:
    """Expand jobs into runs whose start lies in ``[start, end)``, sorted."""
    job_list = list(jobs)
    _check_jobs(job_list)
    start, end = _to_utc(start), _to_utc(end)
    if end <= start:
        raise ScheduleError("simulation end must be after start")
    runs: list[Run] = []
    for job in job_list:
        for fire in iter_fire_times(job.cron, start, inclusive=True):
            if fire >= end:
                break
            runs.append(Run(fire, fire + job.duration, job.name))
            if len(runs) > max_runs:
                raise ScheduleError(f"simulation exceeds max_runs={max_runs}")
    runs.sort()
    return tuple(runs)


def concurrency_profile(runs: Iterable[Run]) -> tuple[ConcurrencyInterval, ...]:
    """Piecewise-constant active-run intervals (count > 0), merged and ordered."""
    events: dict[datetime, list[tuple[int, str]]] = {}
    for run in runs:
        events.setdefault(run.start, []).append((1, run.job))
        events.setdefault(run.end, []).append((-1, run.job))
    active: dict[str, int] = {}
    profile: list[ConcurrencyInterval] = []
    times = sorted(events)
    for index, moment in enumerate(times):
        for delta, job in events[moment]:
            active[job] = active.get(job, 0) + delta
            if active[job] == 0:
                del active[job]
        count = sum(active.values())
        if count == 0 or index + 1 == len(times):
            continue
        jobs = tuple(sorted(active))
        nxt = times[index + 1]
        if profile and profile[-1].end == moment and profile[-1].count == count and profile[-1].jobs == jobs:
            last = profile.pop()
            profile.append(ConcurrencyInterval(last.start, nxt, count, jobs))
        else:
            profile.append(ConcurrencyInterval(moment, nxt, count, jobs))
    return tuple(profile)


def _merge_by_count(intervals: Iterable[ConcurrencyInterval]) -> tuple[ConcurrencyInterval, ...]:
    merged: list[ConcurrencyInterval] = []
    for interval in intervals:
        if merged and merged[-1].end == interval.start and merged[-1].count == interval.count:
            last = merged.pop()
            jobs = tuple(sorted(set(last.jobs) | set(interval.jobs)))
            merged.append(ConcurrencyInterval(last.start, interval.end, last.count, jobs))
        else:
            merged.append(interval)
    return tuple(merged)


def find_maintenance_collisions(
    runs: Iterable[Run], windows: Iterable[MaintenanceWindow]
) -> tuple[MaintenanceCollision, ...]:
    window_list = list(windows)
    collisions = [
        MaintenanceCollision(
            window.name, run, max(run.start, window.start), min(run.end, window.end)
        )
        for run in runs
        for window in window_list
        if run.overlaps(window.start, window.end)
    ]
    collisions.sort(key=lambda c: (c.overlap_start, c.window, c.run))
    return tuple(collisions)


def find_gap_violations(
    runs: Iterable[Run],
    jobs: Iterable[Job],
    min_gap: timedelta | None = None,
) -> tuple[GapViolation, ...]:
    if min_gap is not None and (not isinstance(min_gap, timedelta) or min_gap < timedelta(0)):
        raise ScheduleError("min_gap must be a non-negative timedelta")
    required = {
        job.name: job.min_gap if job.min_gap is not None else min_gap for job in jobs
    }
    by_job: dict[str, list[Run]] = {}
    for run in sorted(runs):
        by_job.setdefault(run.job, []).append(run)
    violations: list[GapViolation] = []
    for name, job_runs in by_job.items():
        need = required.get(name, min_gap)
        if need is None:
            continue
        for previous, following in zip(job_runs, job_runs[1:]):
            gap = following.start - previous.end
            if gap < need:
                violations.append(GapViolation(name, previous, following, gap, need))
    violations.sort(key=lambda v: (v.following.start, v.job))
    return tuple(violations)


def verify_schedule(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
    min_gap: timedelta | None = None,
    max_runs: int = DEFAULT_MAX_RUNS,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and report all conflicts."""
    if max_concurrency is not None and (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ScheduleError("max_concurrency must be a positive integer")
    job_list = list(jobs)
    runs = simulate(job_list, start, end, max_runs=max_runs)
    profile = concurrency_profile(runs)
    peak = max((interval.count for interval in profile), default=0)
    peaks = _merge_by_count(i for i in profile if i.count == peak) if peak else ()
    violations: tuple[ConcurrencyInterval, ...] = ()
    if max_concurrency is not None:
        over = [i for i in profile if i.count > max_concurrency]
        violations = tuple(over)
    return ScheduleReport(
        runs=runs,
        peak_concurrency=peak,
        peaks=peaks,
        concurrency_violations=violations,
        maintenance_collisions=find_maintenance_collisions(runs, windows),
        gap_violations=find_gap_violations(runs, job_list, min_gap),
        max_concurrency=max_concurrency,
    )
