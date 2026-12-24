"""Simulate cron-scheduled jobs and verify them against operational limits.

Each :class:`ScheduledJob` fires on a cron schedule and runs for a fixed
``duration``.  :func:`simulate_runs` expands every job into the :class:`Run`
intervals that *start* inside a half-open UTC horizon ``[start, end)``.
:func:`verify_schedule` then reports:

* the concurrency peak -- the first interval with the most overlapping runs --
  and, when ``max_concurrency`` is given, every interval exceeding it;
* collisions between runs and :class:`MaintenanceWindow` intervals;
* minimum-gap violations, where a job's next run starts less than its
  ``min_gap`` after the previous run ended (a negative gap means the job
  overlaps itself).

All intervals are half-open, so a run ending exactly when another run or a
maintenance window starts does not overlap it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_c06 import CronExpression, iter_fire_times, parse_cron, to_utc


class ScheduleError(ValueError):
    """Raised for invalid jobs, windows or simulation horizons."""


@dataclass(frozen=True)
class ScheduledJob:
    """A job fired by a cron schedule (a string is parsed on construction)."""

    name: str
    schedule: CronExpression
    duration: timedelta
    min_gap: timedelta | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ScheduleError("job name must be a non-empty string")
        if isinstance(self.schedule, str):
            object.__setattr__(self, "schedule", parse_cron(self.schedule))
        elif not isinstance(self.schedule, CronExpression):
            raise ScheduleError(f"job {self.name!r}: schedule must be a cron expression")
        if not isinstance(self.duration, timedelta) or self.duration <= timedelta(0):
            raise ScheduleError(f"job {self.name!r}: duration must be a positive timedelta")
        if self.min_gap is not None and (
            not isinstance(self.min_gap, timedelta) or self.min_gap < timedelta(0)
        ):
            raise ScheduleError(f"job {self.name!r}: min_gap must be a non-negative timedelta")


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
            raise ScheduleError(f"maintenance window {self.name!r} must end after it starts")


@dataclass(frozen=True)
class Run:
    """One execution of a job over ``[start, end)``."""

    job: str
    start: datetime
    end: datetime

    def overlaps(self, start: datetime, end: datetime) -> bool:
        return self.start < end and start < self.end


@dataclass(frozen=True)
class ConcurrencyInterval:
    """An interval during which ``count`` runs (of ``jobs``) are active."""

    start: datetime
    end: datetime
    count: int
    jobs: tuple[str, ...]


@dataclass(frozen=True)
class WindowCollision:
    run: Run
    window: MaintenanceWindow


@dataclass(frozen=True)
class GapViolation:
    """Consecutive runs of ``job`` separated by less than ``required``."""

    job: str
    previous: Run
    following: Run
    gap: timedelta
    required: timedelta


@dataclass(frozen=True)
class ScheduleReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyInterval | None
    concurrency_violations: tuple[ConcurrencyInterval, ...]
    window_collisions: tuple[WindowCollision, ...]
    gap_violations: tuple[GapViolation, ...]

    @property
    def ok(self) -> bool:
        return not (self.concurrency_violations or self.window_collisions or self.gap_violations)


def simulate_runs(
    jobs: Iterable[ScheduledJob], start: datetime, end: datetime
) -> tuple[Run, ...]:
    """Return every run starting in ``[start, end)``, ordered by start then job."""
    start, end = to_utc(start), to_utc(end)
    if end <= start:
        raise ScheduleError("simulation end must be after start")
    runs: list[Run] = []
    seen: set[str] = set()
    for job in jobs:
        if job.name in seen:
            raise ScheduleError(f"duplicate job name {job.name!r}")
        seen.add(job.name)
        for fire_time in iter_fire_times(job.schedule, start, inclusive=True):
            if fire_time >= end:
                break
            runs.append(Run(job.name, fire_time, fire_time + job.duration))
    return tuple(sorted(runs, key=lambda run: (run.start, run.job)))


def concurrency_profile(runs: Sequence[Run]) -> list[ConcurrencyInterval]:
    """Return the consecutive intervals during which at least one run is active."""
    # Ends sort before starts at the same instant because intervals are half-open.
    events = sorted(
        [(run.start, 1, index) for index, run in enumerate(runs)]
        + [(run.end, 0, index) for index, run in enumerate(runs)]
    )
    active: set[int] = set()
    intervals: list[ConcurrencyInterval] = []
    for position, (moment, is_start, index) in enumerate(events):
        if is_start:
            active.add(index)
        else:
            active.discard(index)
        if active and position + 1 < len(events) and events[position + 1][0] > moment:
            intervals.append(
                ConcurrencyInterval(
                    start=moment,
                    end=events[position + 1][0],
                    count=len(active),
                    jobs=tuple(sorted(runs[i].job for i in active)),
                )
            )
    return intervals


def verify_schedule(
    jobs: Iterable[ScheduledJob],
    start: datetime,
    end: datetime,
    *,
    windows: Iterable[MaintenanceWindow] = (),
    max_concurrency: int | None = None,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[start, end)`` and report every conflict found."""
    if max_concurrency is not None and (
        not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool) or max_concurrency < 1
    ):
        raise ScheduleError("max_concurrency must be a positive integer")
    jobs = list(jobs)
    windows = list(windows)
    runs = simulate_runs(jobs, start, end)

    profile = concurrency_profile(runs)
    peak = max(profile, key=lambda interval: interval.count, default=None)
    concurrency_violations = tuple(
        interval
        for interval in profile
        if max_concurrency is not None and interval.count > max_concurrency
    )

    window_collisions = tuple(
        WindowCollision(run, window)
        for run in runs
        for window in windows
        if run.overlaps(window.start, window.end)
    )

    runs_by_job: dict[str, list[Run]] = defaultdict(list)
    for run in runs:
        runs_by_job[run.job].append(run)
    gap_violations: list[GapViolation] = []
    for job in jobs:
        if job.min_gap is None:
            continue
        job_runs = runs_by_job[job.name]
        for previous, following in zip(job_runs, job_runs[1:]):
            gap = following.start - previous.end
            if gap < job.min_gap:
                gap_violations.append(GapViolation(job.name, previous, following, gap, job.min_gap))

    return ScheduleReport(
        runs=runs,
        peak=peak,
        concurrency_violations=concurrency_violations,
        window_collisions=window_collisions,
        gap_violations=tuple(gap_violations),
    )
