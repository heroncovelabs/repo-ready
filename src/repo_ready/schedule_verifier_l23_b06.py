"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

``verify_schedules`` expands every job's cron schedule into runs whose start
falls inside the half-open horizon ``[start, end)``.  Each run occupies the
half-open interval ``[fire_time, fire_time + duration)``, so a run ending at
the exact instant another starts does not overlap it.  The report contains:

* the concurrency peak (highest number of simultaneously active runs, the
  first instant it is reached and the jobs active then), plus every run start
  that pushes concurrency above ``max_concurrency`` when a limit is given;
* every run overlapping a maintenance window;
* every pair of consecutive runs of the same job separated by less than
  ``min_gap`` (a negative gap means the job overlaps itself).

All datetimes are handled in UTC (naive values are interpreted as UTC) and
results are deterministically ordered.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import takewhile

from repo_ready.cron_parser_l23_b06 import (
    CronExpression,
    ensure_utc,
    iter_fire_times,
    parse_cron,
)

_RUN_END, _RUN_START = 0, 1


@dataclass(frozen=True)
class Job:
    """A named cron job; ``schedule`` may be an expression string or parsed."""

    name: str
    schedule: CronExpression | str
    duration: timedelta


@dataclass(frozen=True)
class MaintenanceWindow:
    """A named half-open maintenance interval ``[start, end)``."""

    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Run:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class ConcurrencyPeak:
    count: int
    at: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class ConcurrencyViolation:
    at: datetime
    count: int
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    job: str
    run_start: datetime
    run_end: datetime
    window: str


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_end: datetime
    next_start: datetime
    gap: timedelta


@dataclass(frozen=True)
class VerificationReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    concurrency_violations: tuple[ConcurrencyViolation, ...]
    maintenance_collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def ok(self) -> bool:
        return not (
            self.concurrency_violations or self.maintenance_collisions or self.gap_violations
        )


def verify_schedules(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Sequence[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
    min_gap: timedelta = timedelta(0),
) -> VerificationReport:
    """Simulate ``jobs`` over ``[start, end)`` and report schedule conflicts."""
    start, end = ensure_utc(start), ensure_utc(end)
    if end <= start:
        raise ValueError("horizon end must be after start")
    if max_concurrency is not None and (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ValueError("max_concurrency must be a positive integer")
    if min_gap < timedelta(0):
        raise ValueError("min_gap must not be negative")
    _validate_jobs(jobs)
    windows = _normalize_windows(windows)

    runs = sorted(
        (run for job in jobs for run in _simulate_job(job, start, end)),
        key=lambda run: (run.start, run.job),
    )
    peak, violations = _sweep_concurrency(runs, max_concurrency)
    return VerificationReport(
        runs=tuple(runs),
        peak=peak,
        concurrency_violations=violations,
        maintenance_collisions=_find_collisions(runs, windows),
        gap_violations=_find_gap_violations(runs, min_gap),
    )


def _validate_jobs(jobs: Sequence[Job]) -> None:
    seen: set[str] = set()
    for job in jobs:
        if not isinstance(job.name, str) or not job.name:
            raise ValueError("job name must be a non-empty string")
        if job.name in seen:
            raise ValueError(f"duplicate job name {job.name!r}")
        seen.add(job.name)
        if job.duration <= timedelta(0):
            raise ValueError(f"job {job.name!r} duration must be positive")


def _normalize_windows(windows: Sequence[MaintenanceWindow]) -> list[MaintenanceWindow]:
    normalized = []
    for window in windows:
        window_start, window_end = ensure_utc(window.start), ensure_utc(window.end)
        if window_end <= window_start:
            raise ValueError(f"maintenance window {window.name!r} must end after it starts")
        normalized.append(MaintenanceWindow(window.name, window_start, window_end))
    return sorted(normalized, key=lambda window: (window.start, window.name))


def _simulate_job(job: Job, start: datetime, end: datetime) -> list[Run]:
    schedule = parse_cron(job.schedule) if isinstance(job.schedule, str) else job.schedule
    # Fire times are strictly after the anchor, so step back to include ``start``.
    fire_times = iter_fire_times(schedule, start - timedelta(microseconds=1))
    return [
        Run(job.name, fire_time, fire_time + job.duration)
        for fire_time in takewhile(lambda moment: moment < end, fire_times)
    ]


def _sweep_concurrency(
    runs: Sequence[Run], limit: int | None
) -> tuple[ConcurrencyPeak, tuple[ConcurrencyViolation, ...]]:
    events = sorted(
        [(run.start, _RUN_START, run.job) for run in runs]
        + [(run.end, _RUN_END, run.job) for run in runs]
    )
    active: Counter[str] = Counter()
    peak = ConcurrencyPeak(0, None, ())
    violations = []
    for moment, kind, job in events:
        if kind == _RUN_END:
            active[job] -= 1
            continue
        active[job] += 1
        count = active.total()
        if count > peak.count:
            peak = ConcurrencyPeak(count, moment, tuple(sorted(active.elements())))
        if limit is not None and count > limit:
            violations.append(ConcurrencyViolation(moment, count, tuple(sorted(active.elements()))))
    return peak, tuple(violations)


def _find_collisions(
    runs: Sequence[Run], windows: Sequence[MaintenanceWindow]
) -> tuple[MaintenanceCollision, ...]:
    return tuple(
        MaintenanceCollision(run.job, run.start, run.end, window.name)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    )


def _find_gap_violations(runs: Sequence[Run], min_gap: timedelta) -> tuple[GapViolation, ...]:
    previous_by_job: dict[str, Run] = {}
    violations = []
    for run in runs:
        previous = previous_by_job.get(run.job)
        if previous is not None:
            gap = run.start - previous.end
            if gap < min_gap:
                violations.append(GapViolation(run.job, previous.end, run.start, gap))
        previous_by_job[run.job] = run
    return tuple(violations)
