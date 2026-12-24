"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

``simulate_schedules`` expands every job's cron expression into runs inside a
half-open UTC horizon ``[start, end)``; each run lasts the job's duration.
The report lists:

- the concurrency peak: the highest number of simultaneously active runs,
  the first instant it is reached and the jobs involved (runs are half-open,
  so a run ending exactly when another starts does not overlap it);
- maintenance collisions: runs overlapping a recurring maintenance window,
  itself described by a cron expression and a duration;
- minimum-gap violations: consecutive runs of the same job whose idle time
  (next start minus previous end) is below the job's ``min_gap_minutes``,
  which includes a job overlapping its own previous run.

An optional ``max_concurrency`` turns the peak into a pass/fail check.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_c06 import CronSchedule, parse_cron

# Moves a start instant back just enough for runs firing exactly at it to count.
_EPSILON = timedelta(microseconds=1)


@dataclass(frozen=True)
class ScheduledJob:
    name: str
    expression: str
    duration_minutes: int
    min_gap_minutes: int = 0


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    expression: str
    duration_minutes: int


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
class MaintenanceCollision:
    job: str
    run_start: datetime
    run_end: datetime
    window: str
    window_start: datetime
    window_end: datetime


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_end: datetime
    next_start: datetime
    gap_minutes: float
    required_minutes: int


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


def simulate_schedules(
    jobs: Sequence[ScheduledJob],
    start: datetime,
    end: datetime,
    windows: Sequence[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify them against ``windows``."""
    if end <= start:
        raise ValueError("simulation end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")
    for job in jobs:
        _check_minutes(job.name, "duration_minutes", job.duration_minutes, minimum=1)
        _check_minutes(job.name, "min_gap_minutes", job.min_gap_minutes, minimum=0)
    for window in windows:
        _check_minutes(window.name, "duration_minutes", window.duration_minutes, minimum=1)

    runs_by_job = {
        job.name: _expand(job.name, parse_cron(job.expression), job.duration_minutes, start, end)
        for job in jobs
    }
    runs = tuple(sorted(
        (run for job_runs in runs_by_job.values() for run in job_runs),
        key=lambda run: (run.start, run.job),
    ))
    return SimulationReport(
        runs=runs,
        peak=_concurrency_peak(runs),
        collisions=tuple(_collisions(runs, windows, start, end)),
        gap_violations=tuple(
            violation
            for job in jobs
            for violation in _gap_violations(job, runs_by_job[job.name])
        ),
        max_concurrency=max_concurrency,
    )


def _check_minutes(owner: str, name: str, value: int, minimum: int) -> None:
    if value < minimum:
        raise ValueError(f"{owner}: {name} must be at least {minimum}, got {value}")


def _expand(
    name: str, schedule: CronSchedule, duration_minutes: int, start: datetime, end: datetime
) -> list[Run]:
    duration = timedelta(minutes=duration_minutes)
    runs = []
    for fire in schedule.iter_fire_times(start - _EPSILON):
        if fire >= end:
            break
        runs.append(Run(name, fire, fire + duration))
    return runs


def _concurrency_peak(runs: Sequence[Run]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant because runs are half-open.
    events = sorted(
        [(run.end, 0, index) for index, run in enumerate(runs)]
        + [(run.start, 1, index) for index, run in enumerate(runs)]
    )
    active: set[int] = set()
    peak = ConcurrencyPeak(0, None, ())
    for moment, is_start, index in events:
        if not is_start:
            active.discard(index)
            continue
        active.add(index)
        if len(active) > peak.count:
            jobs = tuple(sorted(runs[i].job for i in active))
            peak = ConcurrencyPeak(len(active), moment, jobs)
    return peak


def _collisions(
    runs: Sequence[Run], windows: Sequence[MaintenanceWindow], start: datetime, end: datetime
) -> list[MaintenanceCollision]:
    latest_run_end = max((run.end for run in runs), default=end)
    collisions = []
    for window in windows:
        duration = timedelta(minutes=window.duration_minutes)
        # Include windows that opened before the horizon but are still open.
        occurrences = _expand(
            window.name, parse_cron(window.expression), window.duration_minutes,
            start - duration, latest_run_end,
        )
        for occurrence in occurrences:
            for run in runs:
                if run.start < occurrence.end and occurrence.start < run.end:
                    collisions.append(MaintenanceCollision(
                        job=run.job,
                        run_start=run.start,
                        run_end=run.end,
                        window=window.name,
                        window_start=occurrence.start,
                        window_end=occurrence.end,
                    ))
    collisions.sort(key=lambda c: (c.run_start, c.job, c.window_start, c.window))
    return collisions


def _gap_violations(job: ScheduledJob, runs: Sequence[Run]) -> list[GapViolation]:
    violations = []
    for previous, following in zip(runs, runs[1:]):
        gap = (following.start - previous.end) / timedelta(minutes=1)
        if gap < job.min_gap_minutes:
            violations.append(GapViolation(
                job=job.name,
                previous_end=previous.end,
                next_start=following.start,
                gap_minutes=gap,
                required_minutes=job.min_gap_minutes,
            ))
    return violations
