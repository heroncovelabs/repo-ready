"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` splits artifacts into a *keep* set and a *prune* set using
grandfather-father-son tiers:

- ``hourly``: the newest artifact in each of the most recent N UTC hours that
  contain artifacts;
- ``daily``: the newest artifact in each of the N most recent UTC calendar days;
- ``weekly``: the newest artifact in each of the N most recent ISO weeks
  (Monday-based, UTC);
- ``monthly``: the newest artifact in each of the N most recent UTC months.

Two protections are applied on top of the tiers and can never be overridden:

- every artifact whose name is pinned is kept;
- the ``min_latest`` newest artifacts are kept even when every tier count is
  zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps are rejected rather than guessed at.  The plan reports the
number of bytes reclaimed by pruning and re-checks its own invariant so that no
pinned or floor-protected artifact is ever marked for deletion.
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
    """A build artifact identified by name, creation time and size in bytes."""

    name: str
    timestamp: datetime
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each tier to keep, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 3

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly"):
            if getattr(self, label) < 0:
                raise ValueError(f"{label} must be >= 0")
        if self.min_latest < 0:
            raise ValueError("min_latest must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted newest first.  ``reasons`` maps each kept
    artifact name to the sorted tuple of reasons it was kept for (``"hourly"``,
    ``"daily"``, ``"weekly"``, ``"monthly"``, ``"latest"``, ``"pinned"``).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        """Total size of the artifacts that are kept."""
        return sum(a.size_bytes for a in self.keep)


def _bucket(tier: str, ts: datetime) -> tuple[int, ...]:
    if tier == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if tier == "daily":
        return (ts.year, ts.month, ts.day)
    if tier == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    if tier == "monthly":
        return (ts.year, ts.month)
    raise ValueError(f"unknown tier {tier!r}")


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Tier buckets are evaluated over every artifact, pinned or not.  Pinned names
    that match no artifact are ignored.  Artifact names must be unique.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name as a deterministic tie-breaker.
    items.sort(key=lambda a: (a.timestamp, a.name), reverse=True)
    pinned_set = set(pinned)

    reasons: dict[str, set[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, set()).add(reason)

    for tier in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, tier)
        if limit <= 0:
            continue
        seen: set[tuple[int, ...]] = set()
        for artifact in items:
            key = _bucket(tier, artifact.timestamp)
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen.add(key)
            mark(artifact, tier)

    for artifact in items[: policy.min_latest]:
        mark(artifact, "latest")
    for artifact in items:
        if artifact.name in pinned_set:
            mark(artifact, "pinned")

    keep = tuple(a for a in items if a.name in reasons)
    prune = tuple(a for a in items if a.name not in reasons)

    # Invariant re-check: protected artifacts must never be pruned.
    protected = pinned_set.intersection(names)
    protected.update(a.name for a in items[: policy.min_latest])
    if any(a.name in protected for a in prune):
        raise RuntimeError("retention invariant violated: protected artifact marked for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={n: tuple(sorted(r)) for n, r in sorted(reasons.items())},
    )
