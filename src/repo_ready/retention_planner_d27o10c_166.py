"""GFS (hourly/daily/weekly/monthly) retention planner for timestamped artifacts.

``plan_retention`` classifies artifacts into a *keep* set and a *prune* set:

- Grandfather-father-son buckets, all in UTC:
  - ``hourly``: the newest ``hourly`` distinct clock hours that contain artifacts;
  - ``daily``: the newest ``daily`` distinct UTC calendar days;
  - ``weekly``: the newest ``weekly`` distinct ISO weeks (Monday start);
  - ``monthly``: the newest ``monthly`` distinct calendar months.
  Within each bucket the newest artifact is kept.
- ``min_latest``: the newest N artifacts are always kept, even if every tier
  count is zero.
- ``pinned``: artifacts with ``pinned=True`` are always kept.

Timestamps must be timezone-aware; they are normalised to UTC. Naive datetimes
are rejected rather than guessed at. Pinned and floor-protected artifacts are
never placed in the prune set; ``plan_retention`` re-checks this invariant
before returning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionError",
    "plan_retention",
]


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if not isinstance(self.created_at, datetime):
            raise RetentionError(f"{self.name}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"{self.name}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"{self.name}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise RetentionError(f"{self.name}: size_bytes must be >= 0")
        # Normalise to UTC so bucketing is independent of the caller's zone.
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _newest_per_bucket(
    ordered: list[Artifact], key, count: int
) -> set[str]:
    """Keep the newest artifact from each of the ``count`` newest buckets.

    ``ordered`` must be sorted newest first, so the first artifact seen for a
    bucket is that bucket's newest.
    """
    if count <= 0:
        return set()
    chosen: dict[object, str] = {}
    for artifact in ordered:
        bucket = key(artifact.created_at)
        if bucket not in chosen:
            chosen[bucket] = artifact.name
    newest_buckets = sorted(chosen, reverse=True)[:count]
    return {chosen[b] for b in newest_buckets}


def _iso_week_key(dt: datetime) -> tuple[int, int]:
    iso = dt.isocalendar()
    return (iso[0], iso[1])


_TIERS = (
    ("hourly", lambda dt: (dt.year, dt.month, dt.day, dt.hour)),
    ("daily", lambda dt: (dt.year, dt.month, dt.day)),
    ("weekly", _iso_week_key),
    ("monthly", lambda dt: (dt.year, dt.month)),
)


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``."""
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    # Newest first; name breaks ties deterministically.
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)

    keep: set[str] = set()
    reasons: dict[str, list[str]] = {}

    def mark(names_: set[str], reason: str) -> None:
        for n in names_:
            keep.add(n)
            reasons.setdefault(n, []).append(reason)

    for artifact in ordered[: policy.min_latest]:
        mark({artifact.name}, "min_latest")
    for artifact in ordered:
        if artifact.pinned:
            mark({artifact.name}, "pinned")

    for tier, key in _TIERS:
        count = getattr(policy, tier)
        mark(_newest_per_bucket(ordered, key, count), tier)

    keep_list = [a for a in ordered if a.name in keep]
    prune_list = [a for a in ordered if a.name not in keep]

    # Invariant: protected artifacts can never be pruned.
    for a in prune_list:
        if a.pinned or a.name in reasons:
            raise RetentionError(f"internal error: protected artifact {a.name} marked for pruning")

    reclaimed = sum(a.size_bytes for a in prune_list)
    return RetentionPlan(
        keep=tuple(sorted(keep_list, key=lambda a: (a.created_at, a.name))),
        prune=tuple(sorted(prune_list, key=lambda a: (a.created_at, a.name))),
        reclaimed_bytes=reclaimed,
        reasons={n: tuple(r) for n, r in reasons.items()},
    )
