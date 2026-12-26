"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

Pure standard library.  :func:`plan_retention` classifies timestamped build
artifacts into a keep set and a prune set.  For each granularity the newest
artifact of each of the ``N`` most recent non-empty buckets is kept: hours,
days, ISO weeks (Monday start) and calendar months, all in UTC.  Naive
timestamps are taken to be UTC; aware ones are converted to UTC.

Safety rules that override the counts, even when every count is zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept.

The plan verifies itself: a pinned or protected artifact in the prune set
raises :class:`RuntimeError`.  Invalid input raises :class:`ValueError` or
:class:`TypeError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Tuple

GRANULARITIES = ("hourly", "daily", "weekly", "monthly")
REASON_PINNED = "pinned"
REASON_LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in GRANULARITIES + ("keep_latest",):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reasons: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0
    protected: Tuple[str, ...] = ()


def to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError("created_at must be a datetime")
    if moment.tzinfo is None or moment.utcoffset() is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _hour(m: datetime) -> tuple:
    return (m.year, m.month, m.day, m.hour)


def _day(m: datetime) -> tuple:
    return (m.year, m.month, m.day)


def _week(m: datetime) -> tuple:
    iso = m.isocalendar()
    return (iso[0], iso[1])


def _month(m: datetime) -> tuple:
    return (m.year, m.month)


_KEYS: Dict[str, Callable[[datetime], tuple]] = {
    "hourly": _hour,
    "daily": _day,
    "weekly": _week,
    "monthly": _month,
}


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    items: List[Artifact] = list(artifacts)
    seen = set()
    for a in items:
        if not isinstance(a, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if not isinstance(a.name, str) or not a.name:
            raise ValueError("artifact name must be a non-empty string")
        if a.name in seen:
            raise ValueError(f"duplicate artifact name: {a.name}")
        seen.add(a.name)
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if a.size_bytes < 0:
            raise ValueError("size_bytes must not be negative")
        to_utc(a.created_at)

    # newest first; name breaks ties deterministically
    ordered = sorted(items, key=lambda a: (to_utc(a.created_at), a.name), reverse=True)
    reasons: Dict[str, List[str]] = {a.name: [] for a in ordered}
    protected = set()

    for a in ordered:
        if a.pinned:
            reasons[a.name].append(REASON_PINNED)
            protected.add(a.name)
    for a in ordered[: policy.keep_latest]:
        reasons[a.name].append(REASON_LATEST)
        protected.add(a.name)

    for gran in GRANULARITIES:
        limit = getattr(policy, gran)
        key = _KEYS[gran]
        buckets = set()
        for a in ordered:
            if len(buckets) >= limit:
                break
            b = key(to_utc(a.created_at))
            if b not in buckets:
                buckets.add(b)
                reasons[a.name].append(gran)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    for a in prune:
        if a.pinned or a.name in protected:
            raise RuntimeError(f"protected artifact marked for deletion: {a.name}")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={n: tuple(r) for n, r in reasons.items() if r},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        protected=tuple(a.name for a in ordered if a.name in protected),
    )
