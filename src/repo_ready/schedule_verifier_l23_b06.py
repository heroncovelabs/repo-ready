"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

``simulate_schedule`` expands every :class:`Job` into concrete runs whose start
falls in the half-open UTC interval ``[start, end)``.  Each run occupies
``[fire_time, fire_time + duration)``.  The report lists:

* the concurrency peak (largest number of simultaneously active runs);
* runs that overlap a :class:`MaintenanceWindow`;
* consecutive runs of the same job separated by less than ``min_gap``
  (a negative gap means a run starts before its predecessor finished).

Output is deterministic: runs are ordered by start time, then job name.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_b06 import CronExpression, iter_fire_times, parse_cron, to_utc


@dataclass(frozen=True)
class Job:
    """A named cron job; ``schedule`` is a cron string or parsed expression."""

    name: str
    schedule: CronExpression | str
    duration: timedelta


@dataclass(frozen=True)
class MaintenanceWindow:
    """A blocked interval ``[start, end)``."""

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
    """The first moment at which ``count`` runs (named in ``jobs``) overlap."""

    count: int
    at: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: Run
    window: str


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_end: datetime
    next_start: datetime
    gap: timedelta


@dataclass(frozen=True)
class SimulationReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def concurrency_exceeded(self) -> bool:
        return self.max_concurrency is not None and self.peak.count > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)


def simulate_schedule(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    *,
    maintenance_windows: Sequence[MaintenanceWindow] = (),
    min_gap: timedelta | None = None,
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` over ``[start, end)`` and report conflicts."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    for job in jobs:
        if job.duration <= timedelta(0):
            raise ValueError(f"job {job.name!r} must have a positive duration")
    windows = [_normalise_window(window) for window in maintenance_windows]

    runs = sorted(
        (run for job in jobs for run in _expand_job(job, start, end)),
        key=lambda run: (run.start, run.job),
    )
    collisions = tuple(
        MaintenanceCollision(run, window.name)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    )
    return SimulationReport(
        runs=tuple(runs),
        peak=_find_peak(runs),
        collisions=collisions,
        gap_violations=_find_gap_violations(runs, min_gap) if min_gap is not None else (),
        max_concurrency=max_concurrency,
    )


def _normalise_window(window: MaintenanceWindow) -> MaintenanceWindow:
    window_start, window_end = to_utc(window.start), to_utc(window.end)
    if window_end <= window_start:
        raise ValueError(f"maintenance window {window.name!r} must end after it starts")
    return MaintenanceWindow(window.name, window_start, window_end)


def _expand_job(job: Job, start: datetime, end: datetime) -> list[Run]:
    cron = parse_cron(job.schedule) if isinstance(job.schedule, str) else job.schedule
    runs = []
    # Fire times are strictly after the anchor, so step back to include ``start``.
    for fire in iter_fire_times(cron, start - timedelta(microseconds=1)):
        if fire >= end:
            break
        runs.append(Run(job.name, fire, fire + job.duration))
    return runs


def _find_peak(runs: Sequence[Run]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant because intervals are half-open.
    events = sorted(
        [(run.start, 1, run.job) for run in runs] + [(run.end, 0, run.job) for run in runs]
    )
    active: dict[str, int] = {}
    best = ConcurrencyPeak(0, None, ())
    for moment, is_start, job in events:
        if is_start:
            active[job] = active.get(job, 0) + 1
            count = sum(active.values())
            if count > best.count:
                best = ConcurrencyPeak(count, moment, tuple(sorted(active)))
        else:
            active[job] -= 1
            if not active[job]:
                del active[job]
    return best


def _find_gap_violations(runs: Sequence[Run], min_gap: timedelta) -> tuple[GapViolation, ...]:
    previous: dict[str, Run] = {}
    violations = []
    for run in runs:
        before = previous.get(run.job)
        if before is not None and run.start - before.end < min_gap:
            violations.append(
                GapViolation(run.job, before.end, run.start, run.start - before.end)
            )
        previous[run.job] = run
    return tuple(violations)
