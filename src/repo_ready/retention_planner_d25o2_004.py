"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` give how many distinct UTC
  periods of each granularity retain an artifact.  Within each period the
  newest artifact is the one kept; periods are counted from the newest
  artifact backwards, skipping periods that hold no artifact.  Weeks follow
  ISO-8601 (Monday start).
- ``keep_latest`` is a safety floor: the newest N artifacts are always kept,
  even when every GFS count is zero.
- Pinned artifacts are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so that the same instant expressed in different offsets lands in
the same period.  The resulting :class:`RetentionPlan` reports the reclaimed
bytes of the prune set and is checked by :func:`verify_plan`, which raises
:class:`RetentionSafetyError` if a pinned or protected artifact would ever be
deleted.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and a size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many periods of each granularity to keep, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of planning: keep/prune partitions and why each kept item stays."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_utc, reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
    protected = frozenset(reasons)

    for label, bucket_of in _BUCKETS:
        limit = getattr(policy, label)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons.setdefault(artifact.name, []).append(label)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if the plan deletes anything protected."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"refusing to prune protected artifact {artifact.name!r}")
    kept = {artifact.name for artifact in plan.keep}
    overlap = kept & {artifact.name for artifact in plan.prune}
    if overlap:
        raise RetentionSafetyError(f"artifacts both kept and pruned: {sorted(overlap)}")
