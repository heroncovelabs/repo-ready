"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

``simulate`` expands every :class:`Job` into runs whose start time falls in the
half-open horizon ``[start, end)`` and reports:

- the concurrency peak: the highest number of simultaneously active runs, the
  first instant it is reached and which jobs are active then.  Runs occupy the
  half-open interval ``[start, start + duration)``, so back-to-back runs do not
  overlap;
- maintenance-window collisions: every run that overlaps a
  :class:`MaintenanceWindow`;
- minimum-gap violations: consecutive runs of the same job whose idle time
  (next start minus previous end) is below ``min_gap``.  With the default gap
  of zero this flags a job that overlaps its own previous run.

All datetimes are normalised to UTC (naive values are treated as UTC) and every
result list is sorted, so the report is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_c06 import CronExpression, iter_fire_times, parse_cron, to_utc


@dataclass(frozen=True)
class Job:
    """A named cron job whose runs last ``duration_minutes``."""

    name: str
    expression: str
    duration_minutes: int
    cron: CronExpression = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("job name must not be empty")
        if self.duration_minutes < 1:
            raise ValueError(f"job {self.name!r}: duration_minutes must be at least 1")
        object.__setattr__(self, "cron", parse_cron(self.expression))

    @property
    def duration(self) -> timedelta:
        return timedelta(minutes=self.duration_minutes)


@dataclass(frozen=True)
class MaintenanceWindow:
    """A named half-open maintenance interval ``[start, end)``."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ValueError(f"maintenance window {self.name!r}: end must be after start")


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
class WindowCollision:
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
class SimulationReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    collisions: tuple[WindowCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def concurrency_exceeded(self) -> bool:
        return self.max_concurrency is not None and self.peak.count > self.max_concurrency

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)


def simulate(
    jobs: Iterable[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    min_gap: timedelta = timedelta(0),
    max_concurrency: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify the resulting schedule."""
    jobs = list(jobs)
    windows = list(windows)
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    if min_gap < timedelta(0):
        raise ValueError("min_gap must not be negative")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs = sorted(
        (
            Run(job.name, fire, fire + job.duration)
            for job in jobs
            for fire in iter_fire_times(job.cron, start, inclusive=True, until=end)
        ),
        key=lambda run: (run.start, run.job),
    )
    return SimulationReport(
        runs=tuple(runs),
        peak=_concurrency_peak(runs),
        collisions=_window_collisions(runs, windows),
        gap_violations=_gap_violations(runs, min_gap),
        max_concurrency=max_concurrency,
    )


def _concurrency_peak(runs: list[Run]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant because intervals are half-open.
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
            peak = ConcurrencyPeak(len(active), moment, tuple(sorted(runs[i].job for i in active)))
    return peak


def _window_collisions(
    runs: list[Run], windows: list[MaintenanceWindow]
) -> tuple[WindowCollision, ...]:
    return tuple(
        WindowCollision(run.job, run.start, run.end, window.name)
        for run in runs
        for window in sorted(windows, key=lambda w: (w.start, w.name))
        if run.start < window.end and window.start < run.end
    )


def _gap_violations(runs: list[Run], min_gap: timedelta) -> tuple[GapViolation, ...]:
    last_run: dict[str, Run] = {}
    violations = []
    for run in runs:
        previous = last_run.get(run.job)
        if previous is not None and run.start - previous.end < min_gap:
            violations.append(
                GapViolation(run.job, previous.end, run.start, run.start - previous.end)
            )
        last_run[run.job] = run
    return tuple(violations)
