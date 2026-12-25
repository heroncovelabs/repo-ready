"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets:

- **hourly / daily / weekly / monthly** counts: for each of the most recent N
  distinct UTC buckets (hour, day, ISO week, or calendar month) that contain
  artifacts, the newest artifact in that bucket is kept.  A count of zero keeps
  nothing for that tier.
- **latest_n floor**: the newest ``latest_n`` artifacts are always kept, even
  when every tier count is zero.
- **pinned**: artifacts flagged ``pinned`` are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing,
so bucket boundaries are UTC midnight / UTC top-of-hour / Monday 00:00 UTC /
first of the month.  Pinned and floor-protected artifacts are never placed in
``prune``; the planner verifies this invariant before returning.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``, created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per GFS tier plus the always-kept ``latest_n`` floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted by (created_at, name)."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: tuple[Artifact, ...] = field(default=())

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _to_utc(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc)


def _newest_per_bucket(ordered: list[Artifact], bucket_key, count: int) -> set[str]:
    """Return names of newest artifact in each of the ``count`` most recent buckets.

    ``ordered`` must be sorted newest first.
    """
    if count <= 0:
        return set()
    selected: set[str] = set()
    seen_buckets: list = []
    for artifact in ordered:
        key = bucket_key(_to_utc(artifact.created_at))
        if key in seen_buckets:
            continue
        if len(seen_buckets) >= count:
            break
        seen_buckets.append(key)
        selected.add(artifact.name)
    return selected


_BUCKETS = {
    "hourly": lambda d: (d.year, d.month, d.day, d.hour),
    "daily": lambda d: (d.year, d.month, d.day),
    "weekly": lambda d: d.isocalendar()[:2],
    "monthly": lambda d: (d.year, d.month),
}


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties deterministically.
    ordered = sorted(items, key=lambda a: (_to_utc(a.created_at), a.name), reverse=True)

    keep_names: set[str] = set()
    for tier, bucket_key in _BUCKETS.items():
        keep_names |= _newest_per_bucket(ordered, bucket_key, getattr(policy, tier))

    keep_names |= {a.name for a in ordered[: policy.latest_n]}
    protected_names = {a.name for a in items if a.pinned} | {
        a.name for a in ordered[: policy.latest_n]
    }
    keep_names |= protected_names

    keep = tuple(a for a in reversed(ordered) if a.name in keep_names)
    prune = tuple(a for a in reversed(ordered) if a.name not in keep_names)
    protected = tuple(a for a in keep if a.name in protected_names)

    if any(a.name in protected_names for a in prune):  # pragma: no cover - invariant
        raise RuntimeError("retention invariant violated: protected artifact marked for prune")
    return RetentionPlan(keep=keep, prune=prune, protected=protected)
