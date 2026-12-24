"""Multi-job cron schedule simulator and conflict verifier.

``simulate_schedule`` expands every job's cron expression into runs over a
UTC horizon ``[start, end)`` and checks them for three kinds of conflict:

- concurrency: a sweep over run intervals finds the highest number of runs
  active at once, when that peak is first reached, and which jobs are in it;
  a ``max_concurrency`` limit flags the report when the peak exceeds it;
- maintenance collisions: any run whose interval overlaps a maintenance
  window;
- minimum-gap violations: consecutive runs of the same job where the idle
  time between one run's end and the next run's start is below the job's
  ``min_gap`` (a negative gap means the job overruns its next fire time).

All intervals are half-open, so a run ending exactly when another run or a
window starts does not conflict with it. Results are sorted, so the same
inputs always produce the same report.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_a06 import CronExpression, iter_fire_times, parse_cron, to_utc


@dataclass(frozen=True)
class Job:
    """A scheduled job: a cron expression, run duration and optional min gap."""

    name: str
    schedule: CronExpression
    duration: timedelta
    min_gap: timedelta | None = None

    @classmethod
    def from_cron(
        cls,
        name: str,
        expression: str,
        duration: timedelta,
        min_gap: timedelta | None = None,
    ) -> Job:
        return cls(name, parse_cron(expression), duration, min_gap)

    def __post_init__(self) -> None:
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"window {self.name!r}: end must be after start")


@dataclass(frozen=True, order=True)
class Run:
    start: datetime
    end: datetime
    job: str


@dataclass(frozen=True)
class ConcurrencyPeak:
    count: int
    at: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    window: str
    run: Run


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
    peak: ConcurrencyPeak
    max_concurrency: int | None
    collisions: tuple[MaintenanceCollision, ...] = ()
    gap_violations: tuple[GapViolation, ...] = ()

    @property
    def exceeds_concurrency(self) -> bool:
        return self.max_concurrency is not None and self.peak.count > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.exceeds_concurrency or self.collisions or self.gap_violations)


def expand_runs(jobs: list[Job], start: datetime, end: datetime) -> list[Run]:
    """Return every run of ``jobs`` that fires in ``[start, end)``, sorted."""
    end = to_utc(end)
    runs: list[Run] = []
    for job in jobs:
        for fire in iter_fire_times(job.schedule, start, inclusive=True):
            if fire >= end:
                break
            runs.append(Run(fire, fire + job.duration, job.name))
    return sorted(runs)


def find_concurrency_peak(runs: list[Run]) -> ConcurrencyPeak:
    """Sweep run intervals and return the first moment of peak concurrency."""
    # Ends sort before starts at the same instant, honouring half-open intervals.
    events = sorted(
        [(run.start, 1, run) for run in runs] + [(run.end, 0, run) for run in runs]
    )
    active: list[Run] = []
    peak = ConcurrencyPeak(0, None, ())
    for moment, is_start, run in events:
        if not is_start:
            active.remove(run)
            continue
        active.append(run)
        if len(active) > peak.count:
            peak = ConcurrencyPeak(len(active), moment, tuple(sorted(r.job for r in active)))
    return peak


def find_maintenance_collisions(
    runs: list[Run], windows: list[MaintenanceWindow]
) -> list[MaintenanceCollision]:
    return [
        MaintenanceCollision(window.name, run)
        for run in runs
        for window in windows
        if run.start < to_utc(window.end) and to_utc(window.start) < run.end
    ]


def find_gap_violations(runs: list[Run], jobs: list[Job]) -> list[GapViolation]:
    violations: list[GapViolation] = []
    for job in jobs:
        if job.min_gap is None:
            continue
        job_runs = [run for run in runs if run.job == job.name]
        for previous, following in zip(job_runs, job_runs[1:]):
            gap = following.start - previous.end
            if gap < job.min_gap:
                violations.append(GapViolation(job.name, previous, following, gap, job.min_gap))
    return violations


def simulate_schedule(
    jobs: list[Job],
    start: datetime,
    end: datetime,
    *,
    windows: list[MaintenanceWindow] | None = None,
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and report every conflict found."""
    if to_utc(end) <= to_utc(start):
        raise ValueError("simulation end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    runs = expand_runs(jobs, start, end)
    return ScheduleReport(
        runs=tuple(runs),
        peak=find_concurrency_peak(runs),
        max_concurrency=max_concurrency,
        collisions=tuple(find_maintenance_collisions(runs, windows or [])),
        gap_violations=tuple(find_gap_violations(runs, jobs)),
    )
