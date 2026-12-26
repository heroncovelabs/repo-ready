"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into a keep set and a prune
set without touching the filesystem:

- Every artifact must carry a timezone-aware timestamp; it is normalised to UTC
  before bucketing, so bucket boundaries are UTC hour, UTC day, ISO week (Monday
  start) and UTC calendar month.
- For each tier with a count ``n > 0`` the newest artifact in each of the ``n``
  most recent distinct buckets is kept.  A count of ``0`` keeps nothing for that
  tier.
- The ``min_latest`` newest artifacts are always kept (safety floor), and so are
  artifacts with ``pinned=True``.  Pinning and the floor hold even when all tier
  counts are zero.
- Reclaimed bytes are the sum of sizes of the prune set.  Before returning, the
  plan is checked so that no pinned or floor-protected artifact is marked for
  deletion; a violation raises ``RuntimeError`` instead of returning a plan.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many recent buckets of each tier to keep, plus the safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``; both tuples are sorted newest first."""

    keep: tuple[Artifact, ...] = field(default_factory=tuple)
    prune: tuple[Artifact, ...] = field(default_factory=tuple)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _tier_keepers(ordered: list[Artifact], tier: str, count: int) -> set[str]:
    """Names of the newest artifact in each of the ``count`` newest buckets."""
    if count == 0:
        return set()
    seen: set[tuple[int, ...]] = set()
    chosen: set[str] = set()
    for art in ordered:  # newest first
        key = _bucket_keys(art.created_at.astimezone(timezone.utc))[tier]
        if key in seen:
            continue
        seen.add(key)
        chosen.add(art.name)
        if len(seen) == count:
            break
    return chosen


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(
        items,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )

    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.min_latest])

    keep_names = set(protected)
    for tier in ("hourly", "daily", "weekly", "monthly"):
        keep_names |= _tier_keepers(ordered, tier, getattr(policy, tier))

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)

    if any(a.name in protected for a in prune):
        raise RuntimeError("retention plan would delete a protected artifact")
    return RetentionPlan(keep=keep, prune=prune)
