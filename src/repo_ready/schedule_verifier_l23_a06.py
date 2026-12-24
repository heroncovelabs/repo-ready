"""Simulate cron-scheduled jobs and verify them against operational rules.

:func:`simulate` expands every :class:`Job` into concrete :class:`Run`
intervals for fire times in a UTC horizon ``[start, end)`` and reports:

* concurrency peaks: the highest number of simultaneously running jobs and
  every interval where that number is reached;
* maintenance collisions: runs overlapping a :class:`MaintenanceWindow`;
* minimum-gap violations: consecutive runs of the same job separated by less
  than the job's ``min_gap`` (a negative gap means the job overlaps itself).

All intervals are half-open, so a run ending exactly when another run or a
window starts does not overlap it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby, pairwise, takewhile

from repo_ready.cron_parser_l23_a06 import CronExpression, parse_cron, to_utc


@dataclass(frozen=True)
class Job:
    """A named cron job; ``schedule`` may be given as a cron string."""

    name: str
    schedule: CronExpression | str
    duration: timedelta
    min_gap: timedelta | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("job name must be non-empty")
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")
        if self.min_gap is not None and self.min_gap < timedelta(0):
            raise ValueError(f"job {self.name!r}: min_gap must be non-negative")
        if isinstance(self.schedule, str):
            object.__setattr__(self, "schedule", parse_cron(self.schedule))


@dataclass(frozen=True)
class MaintenanceWindow:
    """A named maintenance window ``[start, end)``, stored in UTC."""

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
    """One execution of a job over ``[start, end)``."""

    job: str
    start: datetime
    end: datetime

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class ConcurrencyPeak:
    """An interval during which ``count`` runs (of ``jobs``) are active."""

    start: datetime
    end: datetime
    count: int
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class MaintenanceCollision:
    run: Run
    window: MaintenanceWindow


@dataclass(frozen=True)
class GapViolation:
    """Consecutive runs of ``job`` separated by ``gap`` < ``required``."""

    job: str
    previous: Run
    following: Run
    gap: timedelta
    required: timedelta


@dataclass(frozen=True)
class SimulationReport:
    runs: tuple[Run, ...]
    max_concurrency: int
    peaks: tuple[ConcurrencyPeak, ...]
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]
    concurrency_limit: int | None = None

    @property
    def concurrency_exceeded(self) -> bool:
        return self.concurrency_limit is not None and self.max_concurrency > self.concurrency_limit

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.gap_violations or self.concurrency_exceeded)


def simulate(
    jobs: Sequence[Job],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    concurrency_limit: int | None = None,
) -> SimulationReport:
    """Simulate ``jobs`` firing in ``[start, end)`` and verify the result."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    if concurrency_limit is not None and concurrency_limit < 1:
        raise ValueError(f"concurrency_limit must be at least 1, got {concurrency_limit}")
    names = [job.name for job in jobs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate job names: {', '.join(duplicates)}")

    runs = sorted(
        (run for job in jobs for run in _expand(job, start, end)),
        key=lambda run: (run.start, run.job),
    )
    max_concurrency, peaks = _concurrency_peaks(runs)
    windows = tuple(windows)
    collisions = tuple(
        MaintenanceCollision(run, window)
        for run in runs
        for window in windows
        if run.overlaps(window.start, window.end)
    )
    return SimulationReport(
        runs=tuple(runs),
        max_concurrency=max_concurrency,
        peaks=peaks,
        collisions=collisions,
        gap_violations=tuple(violation for job in jobs for violation in _gap_violations(job, runs)),
        concurrency_limit=concurrency_limit,
    )


def _expand(job: Job, start: datetime, end: datetime) -> Iterable[Run]:
    # Fire times are minute-aligned, so start one minute early to include ``start``.
    fire_times = job.schedule.iter_fire_times(start - timedelta(minutes=1))
    for fired in takewhile(lambda moment: moment < end, fire_times):
        if fired >= start:
            yield Run(job.name, fired, fired + job.duration)


def _concurrency_peaks(runs: Sequence[Run]) -> tuple[int, tuple[ConcurrencyPeak, ...]]:
    # Sweep over start (+1) and end (-1) events; ends sort first so that
    # back-to-back runs do not count as concurrent.
    events = sorted(
        [(run.start, 1, index) for index, run in enumerate(runs)]
        + [(run.end, -1, index) for index, run in enumerate(runs)]
    )
    active: set[int] = set()
    segments: list[tuple[datetime, frozenset[int]]] = []
    for moment, group in groupby(events, key=lambda event: event[0]):
        for _, delta, index in group:
            if delta > 0:
                active.add(index)
            else:
                active.discard(index)
        segments.append((moment, frozenset(active)))

    max_concurrency = max((len(members) for _, members in segments), default=0)
    peaks = tuple(
        ConcurrencyPeak(
            start=segment_start,
            end=segment_end,
            count=len(members),
            jobs=tuple(sorted(runs[index].job for index in members)),
        )
        for (segment_start, members), (segment_end, _) in pairwise(segments)
        if max_concurrency and len(members) == max_concurrency
    )
    return max_concurrency, peaks


def _gap_violations(job: Job, runs: Sequence[Run]) -> Iterable[GapViolation]:
    if job.min_gap is None:
        return
    own_runs = [run for run in runs if run.job == job.name]
    for previous, following in pairwise(own_runs):
        gap = following.start - previous.end
        if gap < job.min_gap:
            yield GapViolation(job.name, previous, following, gap, job.min_gap)
