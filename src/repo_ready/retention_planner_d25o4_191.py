"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

For each tier the newest artifact of each of the most recent ``N`` non-empty
buckets (UTC hour, day, ISO week, month) is kept.  Pinned artifacts and the
newest ``min_latest`` artifacts are always kept, even when all counts are zero.
Naive timestamps and invalid inputs raise :class:`RetentionError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for invalid artifacts or policy values."""


@dataclass(frozen=True)
class Artifact:
    name: str
    timestamp: datetime
    size_bytes: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0


def _count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{name} must be a non-negative integer")
    return value


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.timestamp
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise RetentionError(f"artifact {artifact.name!r}: timestamp must be timezone-aware")
    return ts.astimezone(timezone.utc)


def _bucket(tier: str, ts: datetime) -> tuple[int, ...]:
    if tier == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if tier == "daily":
        return (ts.year, ts.month, ts.day)
    if tier == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    return (ts.year, ts.month)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets and total reclaimed bytes."""
    items = list(artifacts)
    counts = {
        "hourly": _count("hourly", policy.hourly),
        "daily": _count("daily", policy.daily),
        "weekly": _count("weekly", policy.weekly),
        "monthly": _count("monthly", policy.monthly),
    }
    min_latest = _count("min_latest", policy.min_latest)
    seen: set[str] = set()
    for a in items:
        if not isinstance(a.name, str) or not a.name:
            raise RetentionError("artifact name must be a non-empty string")
        if a.name in seen:
            raise RetentionError(f"duplicate artifact name {a.name!r}")
        seen.add(a.name)
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise RetentionError(f"artifact {a.name!r}: size_bytes must be a non-negative integer")
        if not isinstance(a.pinned, bool):
            raise RetentionError(f"artifact {a.name!r}: pinned must be a bool")

    stamped = sorted(((_utc(a), a) for a in items), key=lambda p: (p[0], p[1].name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    for a in items:
        if a.pinned:
            mark(a, "pinned")
    for _, a in stamped[:min_latest]:
        mark(a, "latest")
    for tier, n in counts.items():
        buckets: set[tuple[int, ...]] = set()
        for ts, a in stamped:  # newest first, so first hit is the bucket's newest
            if n == 0:
                break
            b = _bucket(tier, ts)
            if b in buckets:
                continue
            if len(buckets) >= n:
                break
            buckets.add(b)
            mark(a, tier)

    keep = tuple(a for _, a in stamped if a.name in reasons)
    prune = tuple(a for _, a in stamped if a.name not in reasons)
    if any(a.pinned for a in prune):  # defensive invariant
        raise RetentionError("pinned artifact marked for deletion")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={k: tuple(v) for k, v in reasons.items()},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
