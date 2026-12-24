"""Multi-job cron schedule simulator and maintenance-window verifier.

:func:`simulate_schedule` expands every :class:`CronJob` into concrete runs
over a UTC horizon ``[start, end)`` and reports:

* the concurrency peak: the largest number of runs active at once, the first
  instant it is reached and the jobs running then;
* maintenance collisions: runs that overlap a :class:`MaintenanceWindow`;
* minimum-gap violations: consecutive runs of the same job separated by less
  than ``min_gap`` (from the end of one run to the start of the next).

Runs and windows are half-open intervals, so a run ending exactly when
another run or a window starts does not overlap it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import takewhile

from repo_ready.cron_parser_l23_d06 import (
    CronExpression,
    iter_fire_times,
    parse_cron,
    to_utc,
)


@dataclass(frozen=True)
class CronJob:
    """A named job fired by ``schedule`` that runs for ``duration``."""

    name: str
    schedule: str
    duration: timedelta
    expression: CronExpression = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("job name must be non-empty")
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")
        object.__setattr__(self, "expression", parse_cron(self.schedule))


@dataclass(frozen=True)
class MaintenanceWindow:
    """A named UTC interval ``[start, end)`` during which no job may run."""

    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", to_utc(self.start))
        object.__setattr__(self, "end", to_utc(self.end))
        if self.end <= self.start:
            raise ValueError(f"window {self.name!r}: end must be after start")


@dataclass(frozen=True)
class Run:
    """One execution of a job over ``[start, end)``."""

    job: str
    start: datetime
    end: datetime

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class ConcurrencyPeak:
    """Largest number of simultaneous runs, when it first occurs and by whom."""

    count: int
    at: datetime | None
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: Run
    window: MaintenanceWindow


@dataclass(frozen=True)
class GapViolation:
    """Consecutive runs of ``job`` whose gap is shorter than required.

    ``gap`` is negative when the runs overlap each other.
    """

    job: str
    previous: Run
    following: Run
    gap: timedelta


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    max_concurrency: int | None = None

    @property
    def ok(self) -> bool:
        """True when no check failed (the peak only counts if a limit is set)."""
        over_limit = (
            self.max_concurrency is not None
            and self.peak.count > self.max_concurrency
        )
        return not (over_limit or self.collisions or self.gap_violations)


def simulate_schedule(
    jobs: Sequence[CronJob],
    start: datetime,
    end: datetime,
    *,
    maintenance_windows: Iterable[MaintenanceWindow] = (),
    min_gap: timedelta | None = None,
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` firing in ``[start, end)`` and verify the schedule."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("end must be after start")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs = tuple(
        sorted(
            (run for job in jobs for run in _expand(job, start, end)),
            key=lambda run: (run.start, run.job),
        )
    )
    windows = tuple(maintenance_windows)
    collisions = tuple(
        MaintenanceCollision(run, window)
        for run in runs
        for window in windows
        if run.overlaps(window.start, window.end)
    )
    gap_violations = _gap_violations(runs, min_gap) if min_gap is not None else ()
    return ScheduleReport(
        runs=runs,
        peak=_concurrency_peak(runs),
        collisions=collisions,
        gap_violations=gap_violations,
        max_concurrency=max_concurrency,
    )


def _expand(job: CronJob, start: datetime, end: datetime) -> Iterable[Run]:
    # Fire times strictly after a microsecond before ``start`` include ``start``.
    fires = iter_fire_times(job.expression, start - timedelta(microseconds=1))
    for fire in takewhile(lambda moment: moment < end, fires):
        yield Run(job.name, fire, fire + job.duration)


def _concurrency_peak(runs: Sequence[Run]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant because runs are half-open.
    events = sorted(
        [(run.start, 1, run.job) for run in runs]
        + [(run.end, -1, run.job) for run in runs]
    )
    active: dict[str, int] = {}
    best = ConcurrencyPeak(count=0, at=None, jobs=())
    count = 0
    for moment, delta, job in events:
        count += delta
        active[job] = active.get(job, 0) + delta
        if count > best.count:
            jobs = tuple(sorted(name for name, n in active.items() if n > 0))
            best = ConcurrencyPeak(count=count, at=moment, jobs=jobs)
    return best


def _gap_violations(runs: Sequence[Run], min_gap: timedelta) -> tuple[GapViolation, ...]:
    previous_by_job: dict[str, Run] = {}
    violations = []
    for run in runs:
        previous = previous_by_job.get(run.job)
        if previous is not None:
            gap = run.start - previous.end
            if gap < min_gap:
                violations.append(GapViolation(run.job, previous, run, gap))
        previous_by_job[run.job] = run
    return tuple(violations)
