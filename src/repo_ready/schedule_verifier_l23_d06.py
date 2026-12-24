"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

:func:`simulate_schedule` expands every :class:`CronJob` into concrete runs
over a UTC horizon ``[start, end)`` and reports:

- **concurrency peaks** - the highest number of simultaneously running jobs
  and every interval during which that peak holds;
- **maintenance collisions** - runs that overlap a :class:`MaintenanceWindow`;
- **minimum-gap violations** - consecutive runs of the same job where the
  next run starts less than ``min_gap`` after the previous run ended (an
  overlapping run produces a negative gap).

All intervals are half-open: a run occupying ``[10:00, 10:05)`` neither
overlaps a run starting at 10:05 nor a window starting at 10:05.  Runs are
included when they *start* inside the horizon.  Output is sorted so identical
inputs always yield an identical report.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_d06 import CronExpression, iter_fire_times, parse_cron, to_utc

DEFAULT_MAX_RUNS = 100_000


@dataclass(frozen=True)
class CronJob:
    """A named cron job; ``duration`` is how long each run occupies."""

    name: str
    expression: str
    duration: timedelta
    cron: CronExpression = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("job name must not be empty")
        if not isinstance(self.duration, timedelta) or self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be a positive timedelta")
        object.__setattr__(self, "cron", parse_cron(self.expression))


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
    start: datetime
    end: datetime
    job: str


@dataclass(frozen=True)
class ConcurrencyPeak:
    """An interval during which ``jobs`` were all running at once."""

    start: datetime
    end: datetime
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: Run
    window: str


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: Run
    following: Run
    gap: timedelta


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak_concurrency: int
    peaks: tuple[ConcurrencyPeak, ...]
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def ok(self) -> bool:
        """True when there are no maintenance collisions or gap violations."""
        return not self.collisions and not self.gap_violations


def simulate_schedule(
    jobs: Iterable[CronJob],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    min_gap: timedelta | None = None,
    max_runs: int = DEFAULT_MAX_RUNS,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and verify them against ``windows``.

    ``min_gap`` enables gap checking between consecutive runs of each job.
    ``max_runs`` bounds the total number of expanded runs; exceeding it raises
    ``ValueError`` instead of silently truncating the simulation.
    """
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("end must be after start")
    if min_gap is not None and min_gap < timedelta(0):
        raise ValueError("min_gap must not be negative")
    jobs = list(jobs)
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs = sorted(_expand_runs(jobs, start, end, max_runs))
    peak, peaks = _concurrency_peaks(runs)
    return ScheduleReport(
        runs=tuple(runs),
        peak_concurrency=peak,
        peaks=peaks,
        collisions=_maintenance_collisions(runs, list(windows)),
        gap_violations=_gap_violations(runs, min_gap) if min_gap is not None else (),
    )


def _expand_runs(
    jobs: list[CronJob], start: datetime, end: datetime, max_runs: int
) -> list[Run]:
    runs: list[Run] = []
    for job in jobs:
        for fire in iter_fire_times(job.cron, start, inclusive=True):
            if fire >= end:
                break
            if len(runs) >= max_runs:
                raise ValueError(f"simulation exceeds max_runs={max_runs}")
            runs.append(Run(start=fire, end=fire + job.duration, job=job.name))
    return runs


def _concurrency_peaks(runs: list[Run]) -> tuple[int, tuple[ConcurrencyPeak, ...]]:
    """Sweep run boundaries and return the peak and the intervals holding it."""
    # At equal instants, ends (0) sort before starts (1): intervals are half-open.
    events = sorted(
        [(run.start, 1, run.job) for run in runs] + [(run.end, 0, run.job) for run in runs]
    )
    active: dict[str, int] = {}
    peak = 0
    peaks: list[ConcurrencyPeak] = []
    for index, (moment, kind, job) in enumerate(events):
        if kind:
            active[job] = active.get(job, 0) + 1
        else:
            active[job] -= 1
            if not active[job]:
                del active[job]
        next_moment = events[index + 1][0] if index + 1 < len(events) else moment
        if next_moment == moment:
            continue  # not a stable interval yet
        level = sum(active.values())
        if level == 0 or level < peak:
            continue
        if level > peak:
            peak, peaks = level, []
        jobs = tuple(sorted(name for name, count in active.items() for _ in range(count)))
        if peaks and peaks[-1].end == moment and peaks[-1].jobs == jobs:
            peaks[-1] = ConcurrencyPeak(peaks[-1].start, next_moment, jobs)
        else:
            peaks.append(ConcurrencyPeak(moment, next_moment, jobs))
    return peak, tuple(peaks)


def _maintenance_collisions(
    runs: list[Run], windows: list[MaintenanceWindow]
) -> tuple[MaintenanceCollision, ...]:
    return tuple(
        MaintenanceCollision(run=run, window=window.name)
        for run in runs
        for window in sorted(windows, key=lambda w: (w.start, w.end, w.name))
        if run.start < window.end and window.start < run.end
    )


def _gap_violations(runs: list[Run], min_gap: timedelta) -> tuple[GapViolation, ...]:
    previous_by_job: dict[str, Run] = {}
    violations: list[GapViolation] = []
    for run in runs:
        previous = previous_by_job.get(run.job)
        if previous is not None:
            gap = run.start - previous.end
            if gap < min_gap:
                violations.append(GapViolation(run.job, previous, run, gap))
        previous_by_job[run.job] = run
    return tuple(violations)
