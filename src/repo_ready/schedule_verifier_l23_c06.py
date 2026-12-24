"""Multi-job schedule simulator and maintenance-window conflict verifier.

Given cron-scheduled jobs (each with a fixed duration), a simulation horizon,
optional maintenance windows, and a minimum idle gap, the simulator reports:

* every occurrence whose start lies in the horizon ``[horizon_start, horizon_end)``;
* the concurrency peak (maximum number of simultaneously running occurrences,
  with the earliest instant it is reached);
* maintenance collisions: occurrences overlapping a window (half-open intervals);
* minimum-gap violations: idle time between consecutive occurrences of the same
  job (previous end to next start) that is smaller than ``min_gap_minutes``.
  Gaps are only measured between occurrences inside the horizon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from .cron_parser_l23_c06 import iter_fire_times, parse_cron, to_utc

__all__ = [
    "Job",
    "MaintenanceWindow",
    "Occurrence",
    "Collision",
    "GapViolation",
    "ScheduleReport",
    "simulate_schedule",
]


@dataclass(frozen=True)
class Job:
    name: str
    expression: str
    duration_minutes: int


@dataclass(frozen=True)
class MaintenanceWindow:
    name: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Occurrence:
    job: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Collision:
    job: str
    start: datetime
    end: datetime
    window: str


@dataclass(frozen=True)
class GapViolation:
    job: str
    previous_end: datetime
    next_start: datetime
    gap_minutes: int


@dataclass(frozen=True)
class ScheduleReport:
    occurrences: Tuple[Occurrence, ...]
    peak_concurrency: int
    peak_time: Optional[datetime]
    collisions: Tuple[Collision, ...] = field(default_factory=tuple)
    gap_violations: Tuple[GapViolation, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when there are no maintenance collisions and no gap violations."""
        return not self.collisions and not self.gap_violations


def _validate_jobs(jobs: Sequence[Job]) -> None:
    seen: set = set()
    for job in jobs:
        if not isinstance(job, Job):
            raise TypeError("jobs must be Job instances")
        if not job.name or not job.name.strip():
            raise ValueError("job name must be non-empty")
        if job.name in seen:
            raise ValueError(f"duplicate job name {job.name!r}")
        seen.add(job.name)
        if isinstance(job.duration_minutes, bool) or not isinstance(job.duration_minutes, int):
            raise TypeError(f"job {job.name!r}: duration_minutes must be an integer")
        if job.duration_minutes < 1:
            raise ValueError(f"job {job.name!r}: duration_minutes must be at least 1")
        parse_cron(job.expression)  # raises CronParseError on malformed expressions


def _validate_windows(windows: Sequence[MaintenanceWindow]) -> None:
    seen: set = set()
    for window in windows:
        if not isinstance(window, MaintenanceWindow):
            raise TypeError("windows must be MaintenanceWindow instances")
        if not window.name or not window.name.strip():
            raise ValueError("window name must be non-empty")
        if window.name in seen:
            raise ValueError(f"duplicate window name {window.name!r}")
        seen.add(window.name)
        if to_utc(window.start) >= to_utc(window.end):
            raise ValueError(f"window {window.name!r}: start must be before end")


def _peak(occurrences: Sequence[Occurrence]) -> Tuple[int, Optional[datetime]]:
    events: List[Tuple[datetime, int]] = []
    for occ in occurrences:
        events.append((occ.start, 1))
        events.append((occ.end, -1))
    # Ends sort before starts at the same instant (-1 < +1), so back-to-back runs do not stack.
    events.sort(key=lambda e: (e[0], e[1]))
    current = 0
    best = 0
    best_time: Optional[datetime] = None
    for moment, delta in events:
        current += delta
        if current > best:
            best = current
            best_time = moment
    return best, best_time


def simulate_schedule(
    jobs: Sequence[Job],
    horizon_start: datetime,
    horizon_end: datetime,
    windows: Sequence[MaintenanceWindow] = (),
    min_gap_minutes: int = 0,
) -> ScheduleReport:
    """Simulate ``jobs`` over ``[horizon_start, horizon_end)`` and check conflicts."""
    _validate_jobs(jobs)
    _validate_windows(windows)
    if isinstance(min_gap_minutes, bool) or not isinstance(min_gap_minutes, int):
        raise TypeError("min_gap_minutes must be an integer")
    if min_gap_minutes < 0:
        raise ValueError("min_gap_minutes must be non-negative")
    start_utc = to_utc(horizon_start)
    end_utc = to_utc(horizon_end)
    if end_utc <= start_utc:
        raise ValueError("horizon_end must be after horizon_start")

    occurrences: List[Occurrence] = []
    for job in jobs:
        expr = parse_cron(job.expression)
        # iter_fire_times is strictly-after, so start one microsecond earlier to include start.
        stream = iter_fire_times(expr, start_utc - timedelta(microseconds=1))
        duration = timedelta(minutes=job.duration_minutes)
        for moment in stream:
            if moment >= end_utc:
                break
            occurrences.append(Occurrence(job=job.name, start=moment, end=moment + duration))
    occurrences.sort(key=lambda o: (o.start, o.job))

    peak, peak_time = _peak(occurrences)

    collisions: List[Collision] = []
    for occ in occurrences:
        for window in windows:
            if occ.start < to_utc(window.end) and to_utc(window.start) < occ.end:
                collisions.append(
                    Collision(job=occ.job, start=occ.start, end=occ.end, window=window.name)
                )

    gaps: List[GapViolation] = []
    by_job: Dict[str, List[Occurrence]] = {}
    for occ in occurrences:
        by_job.setdefault(occ.job, []).append(occ)
    for job in jobs:
        runs = by_job.get(job.name, [])
        for prev, nxt in zip(runs, runs[1:]):
            gap = int((nxt.start - prev.end).total_seconds() // 60)
            if gap < min_gap_minutes:
                gaps.append(
                    GapViolation(
                        job=job.name,
                        previous_end=prev.end,
                        next_start=nxt.start,
                        gap_minutes=gap,
                    )
                )

    return ScheduleReport(
        occurrences=tuple(occurrences),
        peak_concurrency=peak,
        peak_time=peak_time,
        collisions=tuple(collisions),
        gap_violations=tuple(gaps),
    )
