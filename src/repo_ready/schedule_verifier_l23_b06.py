"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

``simulate_schedule`` expands every job's cron expression over a half-open UTC
interval ``[start, end)`` into runs lasting ``duration_minutes`` and reports:

* the concurrency peak (most runs active at once, when it first happens and
  which jobs are involved), checked against an optional ``max_concurrency``;
* collisions between runs and maintenance windows (both half-open, so a run
  ending exactly when a window opens does not collide);
* minimum-gap violations, where a job's next run starts less than the job's
  ``min_gap_minutes`` after its previous run ended (self-overlap included).

Only runs starting inside the interval are simulated.  Output is sorted and
independent of job ordering.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_b06 import CronExpression, iter_fire_times, parse_cron, to_utc


@dataclass(frozen=True)
class Job:
    """A scheduled job: cron expression, run duration and required idle gap."""

    name: str
    expression: str
    duration_minutes: int
    min_gap_minutes: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("job name must be non-empty")
        if self.duration_minutes < 1:
            raise ValueError(f"job {self.name!r}: duration_minutes must be at least 1")
        if self.min_gap_minutes < 0:
            raise ValueError(f"job {self.name!r}: min_gap_minutes must be non-negative")


@dataclass(frozen=True)
class MaintenanceWindow:
    """A half-open UTC interval ``[start, end)`` during which no job may run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ValueError(f"window {self.name!r}: end must be after start")


@dataclass(frozen=True, order=True)
class Run:
    """One simulated execution of a job over ``[start, end)``."""

    start: datetime
    end: datetime
    job: str


@dataclass(frozen=True)
class WindowCollision:
    window: str
    run: Run


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: Run
    following: Run
    gap_minutes: float
    required_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak_concurrency: int
    peak_at: datetime | None
    peak_jobs: tuple[str, ...]
    max_concurrency: int | None
    collisions: tuple[WindowCollision, ...] = ()
    gap_violations: tuple[GapViolation, ...] = ()

    @property
    def concurrency_exceeded(self) -> bool:
        return self.max_concurrency is not None and self.peak_concurrency > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.concurrency_exceeded or self.collisions or self.gap_violations)


def _expand_runs(job: Job, expr: CronExpression, start: datetime, end: datetime) -> list[Run]:
    duration = timedelta(minutes=job.duration_minutes)
    return [Run(fire, fire + duration, job.name) for fire in iter_fire_times(expr, start, end)]


def _concurrency_peak(runs: Sequence[Run]) -> tuple[int, datetime | None, tuple[str, ...]]:
    # Ends sort before starts at the same instant because intervals are half-open.
    events = sorted([(run.start, 1, run) for run in runs] + [(run.end, -1, run) for run in runs])
    active: list[Run] = []
    peak, peak_at, peak_jobs = 0, None, ()
    for moment, delta, run in events:
        if delta > 0:
            active.append(run)
        else:
            active.remove(run)
        if len(active) > peak:
            peak, peak_at = len(active), moment
            peak_jobs = tuple(sorted(r.job for r in active))
    return peak, peak_at, peak_jobs


def _collisions(runs: Sequence[Run], windows: Sequence[MaintenanceWindow]) -> list[WindowCollision]:
    return [
        WindowCollision(window.name, run)
        for run in runs
        for window in windows
        if run.start < window.end and window.start < run.end
    ]


def _gap_violations(job: Job, runs: Sequence[Run]) -> list[GapViolation]:
    violations = []
    for previous, following in zip(runs, runs[1:]):
        gap = (following.start - previous.end).total_seconds() / 60
        if gap < job.min_gap_minutes:
            violations.append(
                GapViolation(job.name, previous, following, gap, job.min_gap_minutes)
            )
    return violations


def simulate_schedule(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    windows: Sequence[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify them against the constraints."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    all_runs: list[Run] = []
    gap_violations: list[GapViolation] = []
    for job in sorted(jobs, key=lambda j: j.name):
        runs = _expand_runs(job, parse_cron(job.expression), start, end)
        all_runs.extend(runs)
        gap_violations.extend(_gap_violations(job, runs))
    all_runs.sort()

    peak, peak_at, peak_jobs = _concurrency_peak(all_runs)
    collisions = _collisions(all_runs, sorted(windows, key=lambda w: (w.start, w.name)))
    gap_violations.sort(key=lambda v: (v.following.start, v.job))
    return ScheduleReport(
        runs=tuple(all_runs),
        peak_concurrency=peak,
        peak_at=peak_at,
        peak_jobs=peak_jobs,
        max_concurrency=max_concurrency,
        collisions=tuple(collisions),
        gap_violations=tuple(gap_violations),
    )
