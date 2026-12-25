"""GFS (hourly/daily/weekly/monthly) artifact retention planner with pin protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")

    @property
    def utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0
    kept_bytes: int = 0


def _hour(a: Artifact) -> tuple:
    t = a.utc
    return (t.year, t.month, t.day, t.hour)


def _day(a: Artifact) -> tuple:
    t = a.utc
    return (t.year, t.month, t.day)


def _week(a: Artifact) -> tuple:
    iso = a.utc.isocalendar()
    return (iso[0], iso[1])


def _month(a: Artifact) -> tuple:
    t = a.utc
    return (t.year, t.month)


_TIERS: tuple[tuple[str, Callable[[Artifact], tuple]], ...] = (
    ("hourly", _hour),
    ("daily", _day),
    ("weekly", _week),
    ("monthly", _month),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split artifacts into keep/prune sets.

    For each tier, the newest artifact of each of the ``count`` most recent
    populated buckets (UTC) is kept. Pinned artifacts and the newest
    ``keep_latest`` artifacts are always kept.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    ordered = sorted(items, key=lambda a: (a.utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    for a in ordered:
        if a.pinned:
            mark(a, "pinned")
    for a in ordered[: policy.keep_latest]:
        mark(a, "latest")
    for tier, keyfn in _TIERS:
        count = getattr(policy, tier)
        seen: set[tuple] = set()
        for a in ordered:  # newest first: first seen in a bucket is its newest
            if len(seen) >= count:
                break
            k = keyfn(a)
            if k in seen:
                continue
            seen.add(k)
            mark(a, tier)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    if any(a.pinned for a in prune):  # defensive invariant
        raise AssertionError("pinned artifact scheduled for pruning")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={k: tuple(v) for k, v in reasons.items()},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        kept_bytes=sum(a.size_bytes for a in keep),
    )
