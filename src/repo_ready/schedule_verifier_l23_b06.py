"""Multi-job cron schedule simulator and maintenance-window conflict verifier.

``simulate_schedule`` expands every job's cron expression into runs whose
start falls in ``[start, end)``; each run lasts the job's ``duration`` and is
treated as the half-open interval ``[run.start, run.end)``. From those runs
it reports:

- the concurrency peak: the highest number of simultaneously active runs, the
  first moment it is reached and which jobs are active then (a run ending at
  the same instant another starts does not overlap it);
- maintenance collisions: runs overlapping a maintenance window;
- minimum-gap violations: consecutive runs of the same job separated by less
  than ``min_gap`` from the end of one to the start of the next.

``report.ok`` is true when there are no collisions or gap violations and the
peak does not exceed ``max_concurrency`` (when given).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from repo_ready.cron_parser_l23_b06 import as_utc, iter_fire_times, parse_cron


@dataclass(frozen=True)
class Job:
    name: str
    expression: str
    duration: timedelta

    def __post_init__(self) -> None:
        if self.duration <= timedelta(0):
            raise ValueError(f"job {self.name!r}: duration must be positive")


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", as_utc(self.start))
        object.__setattr__(self, "end", as_utc(self.end))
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
class MaintenanceCollision:
    run: Run
    window: str


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous: Run
    following: Run
    gap: timedelta  # negative when the runs overlap


@dataclass(frozen=True)
class SimulationReport:
    runs: tuple[Run, ...]
    peak: ConcurrencyPeak
    max_concurrency: int | None
    collisions: tuple[MaintenanceCollision, ...]
    gap_violations: tuple[GapViolation, ...]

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
    windows: Iterable[MaintenanceWindow] = (),
    min_gap: timedelta | None = None,
    max_concurrency: int | None = None,
) -> SimulationReport:
    start, end = as_utc(start), as_utc(end)
    if end <= start:
        raise ValueError("simulation end must be after start")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("job names must be unique")

    runs = sorted(
        (run for job in jobs for run in _expand_runs(job, start, end)),
        key=lambda run: (run.start, run.job),
    )
    return SimulationReport(
        runs=tuple(runs),
        peak=_find_peak(runs),
        max_concurrency=max_concurrency,
        collisions=_find_collisions(runs, windows),
        gap_violations=_find_gap_violations(runs, min_gap) if min_gap is not None else (),
    )


def _expand_runs(job: Job, start: datetime, end: datetime) -> Iterable[Run]:
    expression = parse_cron(job.expression)
    for fire in iter_fire_times(expression, start, inclusive=True):
        if fire >= end:
            return
        yield Run(job.name, fire, fire + job.duration)


def _find_peak(runs: Sequence[Run]) -> ConcurrencyPeak:
    # Ends sort before starts at the same instant, so touching runs do not overlap.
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
            peak = ConcurrencyPeak(
                len(active), moment, tuple(sorted(runs[i].job for i in active))
            )
    return peak


def _find_collisions(
    runs: Sequence[Run], windows: Iterable[MaintenanceWindow]
) -> tuple[MaintenanceCollision, ...]:
    windows = tuple(windows)
    return tuple(
        MaintenanceCollision(run, window.name)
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
                violations.append(GapViolation(run.job, previous, run, gap))
        previous_by_job[run.job] = run
    return tuple(violations)
