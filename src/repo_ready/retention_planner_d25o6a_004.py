"""GFS retention planner for timestamped build artifacts.

Artifacts are classified into keep and prune sets using a
grandfather-father-son scheme: for each granularity (hourly, daily, weekly,
monthly) the newest artifact in each of the ``N`` most recent buckets that
contain an artifact is kept.  Buckets are computed in UTC; weeks follow ISO
8601 (Monday start).

Two safety rules always apply, even when every retention count is zero:

* pinned artifacts are never pruned;
* the ``keep_latest`` newest artifacts form a safety floor and are never
  pruned.

Pinned and floor artifacts are "protected".  Every plan is verified before it
is returned so a protected artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

GRANULARITIES = ("hourly", "daily", "weekly", "monthly")

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: tuple(ts.isocalendar())[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per granularity plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*GRANULARITIES, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes or duplicate
    names, and :class:`RetentionSafetyError` if the resulting plan would
    delete a protected artifact.
    """
    ordered = sorted(
        _validated(artifacts),
        key=lambda artifact: (artifact.created_at, artifact.name),
        reverse=True,
    )
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for granularity in GRANULARITIES:
        limit = getattr(policy, granularity)
        bucket_key = _BUCKET_KEYS[granularity]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(granularity)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact marked for deletion: {artifact.name}")


def _validated(artifacts: Iterable[Artifact]) -> list[Artifact]:
    result: list[Artifact] = []
    names: set[str] = set()
    for artifact in artifacts:
        created_at = artifact.created_at
        if created_at.tzinfo is None or created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        names.add(artifact.name)
        result.append(
            Artifact(
                name=artifact.name,
                created_at=created_at.astimezone(timezone.utc),
                size_bytes=artifact.size_bytes,
                pinned=artifact.pinned,
            )
        )
    return result
