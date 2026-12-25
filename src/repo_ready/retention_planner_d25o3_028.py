"""Plan grandfather-father-son (GFS) pruning of timestamped build artifacts.

``plan_retention`` sorts artifacts newest first and, for each granularity of a
``RetentionPolicy`` (hourly, daily, weekly, monthly), keeps the newest artifact
of each of the most recent N distinct buckets.  Buckets are computed in UTC:

- hourly: calendar hour;
- daily: calendar date;
- weekly: ISO 8601 week (Monday to Sunday);
- monthly: calendar month.

Two safety rules apply regardless of the counts, even when they are all zero:
pinned artifacts are always kept, and the newest ``keep_latest`` artifacts
form a safety floor that is never pruned.  Before returning, the plan is
verified so that no pinned or protected artifact is ever marked for deletion.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  Identical input always yields an identical plan regardless of
input order.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionError",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

BucketKey = Callable[[datetime], Hashable]

# Granularities in the order they are applied, with their UTC bucket keys.
_BUCKETS: tuple[tuple[str, BucketKey], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: tuple(ts.isocalendar())[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies, or an unsafe plan."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise RetentionError(f"retention count {name!r} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Artifacts to keep and prune, newest first, with keep reasons by name."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionError`` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionError(f"protected artifact {artifact.name!r} marked for deletion")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for granularity, bucket_key in _BUCKETS:
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(granularity)

    protected = frozenset(
        name for name, why in reasons.items() if "pinned" in why or "latest" in why
    )
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan
