"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so that the same instant always lands in the same bucket.

For each granularity (hourly, daily, weekly, monthly) the artifacts are walked
newest first and the newest artifact of each distinct bucket is kept until the
configured number of buckets has been filled.  Buckets are:

- hourly: UTC calendar hour;
- daily: UTC calendar date;
- weekly: ISO 8601 week (Monday to Sunday);
- monthly: UTC calendar month.

Two safety rules apply regardless of the counts, even when all are zero:

- every artifact with ``pinned=True`` is kept;
- the ``keep_latest`` newest artifacts are kept as a safety floor.

The resulting :class:`RetentionPlan` reports the reasons each artifact was
kept, the bytes reclaimed by pruning, and is verified on construction so that
a pinned or protected artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*_BUCKETS, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of a retention run; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        verify_plan(self)

    @property
    def protected(self) -> frozenset[str]:
        """Names kept by a safety rule (pinned or latest-N floor)."""
        return frozenset(
            name for name, why in self.reasons.items() if "pinned" in why or "latest" in why
        )

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for deletion."""
    protected = plan.protected
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise ValueError(f"protected artifact {artifact.name!r} must not be pruned")
    kept_names = {artifact.name for artifact in plan.keep}
    if kept_names & {artifact.name for artifact in plan.prune}:
        raise ValueError("an artifact cannot be both kept and pruned")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    names = [artifact.name for artifact in artifacts]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")

    for granularity, bucket_of in _BUCKETS.items():
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons.setdefault(artifact.name, []).append(granularity)

    return RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
