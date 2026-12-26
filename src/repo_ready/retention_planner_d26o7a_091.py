"""GFS-style retention planner for timestamped build artifacts.

Artifacts are classified into ``keep`` and ``prune`` sets using grandfather-
father-son retention: for each of the hourly, daily, weekly and monthly
granularities the newest artifact of each of the most recent *N* buckets is
kept (buckets are computed in UTC).  Two protections always apply and override
any count:

* pinned artifacts are never pruned, and
* the ``min_latest`` newest artifacts form a safety floor that is never pruned,
  even when every retention count is zero.

The planner is pure: it never deletes anything.  :func:`plan_retention`
returns a :class:`RetentionPlan` that reports the kept and pruned artifacts,
the bytes that pruning would reclaim, and is verified so that no protected
artifact can appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "bucket_keys",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, and the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: keep/prune sets, reclaimed bytes and reasons."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def bucket_keys(created_at: datetime) -> dict[str, Any]:
    """Return the UTC bucket identifier of ``created_at`` for each granularity."""
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    utc = created_at.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def _sort_key(artifact: Artifact) -> tuple[datetime, str]:
    return (artifact.created_at, artifact.name)


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=_sort_key, reverse=True)  # newest first
    reasons: dict[str, set[str]] = {a.name: set() for a in ordered}

    # Protections first: pinned artifacts and the latest-N safety floor.
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].add("pinned")
    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.name].add("latest")

    # GFS buckets: newest artifact in each of the N most recent buckets.
    granularities = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for granularity, count in granularities.items():
        if count == 0:
            continue
        seen: dict[Any, Artifact] = {}
        for artifact in ordered:  # newest first, so first hit is the newest
            key = bucket_keys(artifact.created_at)[granularity]
            seen.setdefault(key, artifact)
        recent_buckets = sorted(seen, reverse=True)[:count]
        for key in recent_buckets:
            reasons[seen[key].name].add(granularity)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for artifact in sorted(ordered, key=_sort_key):  # oldest first for output
        if reasons[artifact.name]:
            keep.append(artifact)
        else:
            prune.append(artifact)

    protected = {a.name for a in items if a.pinned} | {
        a.name for a in ordered[: policy.min_latest]
    }
    if any(a.name in protected for a in prune):  # defensive invariant
        raise AssertionError("retention plan would prune a protected artifact")

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={name: tuple(sorted(r)) for name, r in reasons.items() if r},
    )
