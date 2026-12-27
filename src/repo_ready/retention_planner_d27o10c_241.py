"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune``
set using grandfather-father-son rules:

- ``hourly``: the newest artifact in each of the most recent N distinct UTC
  hours;
- ``daily``: the newest artifact in each of the most recent N distinct UTC
  calendar days;
- ``weekly``: the newest artifact in each of the most recent N distinct ISO
  weeks (Monday-start, UTC);
- ``monthly``: the newest artifact in each of the most recent N distinct UTC
  calendar months.

Two kinds of artifact are always kept regardless of the counts:

- artifacts marked ``pinned``;
- the ``min_keep`` newest artifacts (a safety floor, default 1).

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive datetimes are rejected rather than guessed at.  The planner never
touches the filesystem; callers decide what to delete.
"""

from __future__ import annotations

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
    """A named build artifact with a creation time and size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts for GFS retention plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_keep: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_keep"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: ``keep`` and ``prune`` are newest-first and disjoint."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int = field(default=0)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _bucket_keys(moment: datetime) -> dict[str, tuple]:
    utc = moment.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.
    """
    policy = policy or RetentionPolicy()

    names = [a.name for a in artifacts]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so the result is deterministic.
    ordered = sorted(artifacts, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    keep_names: set[str] = set()

    # Protected: pinned artifacts and the latest-N safety floor.
    for artifact in ordered:
        if artifact.pinned:
            keep_names.add(artifact.name)
    for artifact in ordered[: policy.min_keep]:
        keep_names.add(artifact.name)

    # GFS buckets: keep the newest unpinned artifact of each of the N most
    # recent buckets.  Pinned artifacts are overrides and do not use up slots.
    unpinned = [a for a in ordered if not a.pinned]
    for level in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, level)
        if limit == 0:
            continue
        seen: dict[tuple, str] = {}  # bucket key -> newest artifact name in it
        for artifact in unpinned:  # newest first, so first hit is the newest
            key = _bucket_keys(artifact.created_at)[level]
            if key not in seen:
                seen[key] = artifact.name
        # Dict insertion order is newest-first bucket order.
        for name in list(seen.values())[:limit]:
            keep_names.add(name)

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)

    # Invariant: no protected artifact may ever be marked for deletion.
    for artifact in prune:
        if artifact.pinned:
            raise RuntimeError(f"pinned artifact {artifact.name!r} marked for pruning")
    protected = set(ordered[: policy.min_keep]) | {a for a in ordered if a.pinned}
    if any(a in protected for a in prune):
        raise RuntimeError("protected artifact marked for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
