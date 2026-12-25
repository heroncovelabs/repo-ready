"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into keep and prune sets:

- for each period (hourly, daily, weekly, monthly) the newest artifact of each
  of the ``N`` most recent UTC buckets that contain an artifact is kept, where
  ``N`` is the policy count for that period;
- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept as a safety floor, even
  when every period count is zero.

Timestamps must be timezone-aware; they are converted to UTC before bucketing
so the plan does not depend on the local offset of the input.  Weeks are ISO
weeks (Monday to Sunday).  Every kept artifact carries the reasons it was kept,
and the plan reports the bytes reclaimed by deleting the prune set.  Before a
plan is returned it is checked by :func:`verify_plan`, so a pinned or protected
artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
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

REASON_PINNED = "pinned"
REASON_LATEST = "latest"

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must not be empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per period plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*_BUCKET_KEYS, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def keep(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            keep(artifact, REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        keep(artifact, REASON_LATEST)
    protected = frozenset(reasons)

    for period, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(_utc(artifact))
            if bucket not in seen:
                seen.add(bucket)
                keep(artifact, period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a pinned or protected artifact."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {', '.join(unsafe)}")
