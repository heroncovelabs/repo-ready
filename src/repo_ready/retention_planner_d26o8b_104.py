"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` splits artifacts into a keep set and a prune set using
grandfather-father-son buckets evaluated in UTC:

- ``hourly``: keep the newest artifact in each of the N most recent hours;
- ``daily``: keep the newest artifact in each of the N most recent days;
- ``weekly``: keep the newest artifact in each of the N most recent ISO weeks
  (weeks start on Monday);
- ``monthly``: keep the newest artifact in each of the N most recent calendar
  months.

Protected artifacts are never pruned: pinned artifacts and the ``min_latest``
newest artifacts (a safety floor that applies even when every count is zero).
Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  The returned ``RetentionPlan`` reports the bytes that pruning
would reclaim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"created_at for {self.name!r} must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of hourly/daily/weekly/monthly buckets to keep, plus a floor.

    ``min_latest`` is the number of newest artifacts that are always kept,
    regardless of the bucket counts.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, label)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{label} must be an int")
            if value < 0:
                raise ValueError(f"{label} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and to prune, newest first."""

    keep: list[Artifact] = field(default_factory=list)
    prune: list[Artifact] = field(default_factory=list)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for pruning."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _bucket_keys(created_at: datetime) -> dict[str, tuple]:
    utc = created_at.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(
    artifacts: list[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Artifact names must be unique.  Pinned artifacts and the ``min_latest``
    newest artifacts are always kept.
    """
    if policy is None:
        policy = RetentionPolicy()

    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(artifacts, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    kept: set[str] = set()

    for artifact in ordered[: policy.min_latest]:
        kept.add(artifact.name)
    for artifact in ordered:
        if artifact.pinned:
            kept.add(artifact.name)

    limits = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for granularity, limit in limits.items():
        if limit == 0:
            continue
        seen_buckets: list[tuple] = []
        for artifact in ordered:
            key = _bucket_keys(artifact.created_at)[granularity]
            if key in seen_buckets:
                continue
            seen_buckets.append(key)
            if len(seen_buckets) > limit:
                break
            kept.add(artifact.name)

    keep = [a for a in ordered if a.name in kept]
    prune = [a for a in ordered if a.name not in kept]

    protected_names = {a.name for a in ordered if a.pinned} | {
        a.name for a in ordered[: policy.min_latest]
    }
    if any(a.name in protected_names for a in prune):
        raise RuntimeError("protected artifact selected for pruning")

    return RetentionPlan(keep=keep, prune=prune)
