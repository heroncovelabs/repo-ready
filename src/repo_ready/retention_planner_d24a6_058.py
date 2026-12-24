"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Every timestamp must be timezone-aware; it is normalised to UTC before
bucketing so that artifacts produced in different zones line up.

For each tier the artifacts are grouped into calendar buckets in UTC:

- ``hourly``: the same date and hour;
- ``daily``: the same date;
- ``weekly``: the same ISO year and week (weeks start on Monday);
- ``monthly``: the same year and month.

A tier with count ``N`` keeps the newest artifact of each of the ``N`` most
recent buckets that contain any artifact.  On top of the tiers two safety
rules always apply, even when every count is zero:

- pinned artifacts are never pruned;
- the newest ``keep_latest`` artifacts are never pruned.

The plan records why each kept artifact survived and how many bytes pruning
would reclaim.  Before it is returned the plan is verified so that no pinned
or protected artifact can ever be marked for deletion.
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


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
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

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for tier in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, tier) < 0:
                raise ValueError(f"{tier} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


def _newest_per_bucket(
    ordered: Sequence[Artifact], bucket_of: Callable[[datetime], Hashable], count: int
) -> list[Artifact]:
    """Return the newest artifact of each of the ``count`` most recent buckets."""
    chosen: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in ordered:
        if len(chosen) >= count:
            break
        bucket = bucket_of(artifact.created_at_utc)
        if bucket not in seen:
            seen.add(bucket)
            chosen.append(artifact)
    return chosen


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if the plan prunes a protected artifact."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"artifact {artifact.name!r} is protected but marked for deletion"
            )


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(
        artifacts, key=lambda artifact: (artifact.created_at_utc, artifact.name), reverse=True
    )
    reasons: dict[str, list[str]] = {}

    def mark(selected: Sequence[Artifact], reason: str) -> None:
        for artifact in selected:
            reasons.setdefault(artifact.name, []).append(reason)

    pinned = [artifact for artifact in ordered if artifact.pinned]
    latest = ordered[: policy.keep_latest]
    mark(pinned, "pinned")
    mark(latest, "latest")
    for tier, bucket_of in _BUCKETS.items():
        mark(_newest_per_bucket(ordered, bucket_of, getattr(policy, tier)), tier)

    protected = frozenset(artifact.name for artifact in [*pinned, *latest])
    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if artifact.name in reasons),
        prune=tuple(artifact for artifact in ordered if artifact.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan
