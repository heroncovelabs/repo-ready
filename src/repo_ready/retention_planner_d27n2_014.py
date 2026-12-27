"""GFS (hourly/daily/weekly/monthly) artifact retention planner with pins."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable


@dataclass(frozen=True)
class Artifact:
    name: str
    timestamp: datetime
    size: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _check_count(label: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.timestamp
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"timestamp of {artifact.name!r} must be timezone-aware")
    return ts.astimezone(timezone.utc)


_BUCKETS: dict[str, Callable[[datetime], tuple]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split artifacts into keep and prune sets.

    Pinned artifacts and the newest ``min_latest`` artifacts are always kept.
    For each granularity, the newest artifact of each of the most recent N
    distinct (UTC) buckets is kept.
    """
    for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        _check_count(label, getattr(policy, label))
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for a in items:
        if isinstance(a.size, bool) or not isinstance(a.size, int) or a.size < 0:
            raise ValueError(f"size of {a.name!r} must be a non-negative integer")
    times = {a.name: _utc(a) for a in items}
    ordered = sorted(items, key=lambda a: (times[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    for a in ordered:
        if a.pinned:
            mark(a, "pinned")
    for a in ordered[: policy.min_latest]:
        mark(a, "latest")
    for kind, keyfn in _BUCKETS.items():
        limit = getattr(policy, kind)
        seen: set[tuple] = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            key = keyfn(times[a.name])
            if key not in seen:
                seen.add(key)
                mark(a, kind)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    if any(a.pinned for a in prune):
        raise RuntimeError("pinned artifact marked for deletion")
    if any(a.name in {p.name for p in prune} for a in ordered[: policy.min_latest]):
        raise RuntimeError("protected artifact marked for deletion")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size for a in prune),
        reasons={k: tuple(v) for k, v in reasons.items()},
    )
