"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  All timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.

Artifacts are kept when any of the following rules match (an artifact may
match several, and every matching rule is recorded in ``reasons``):

- ``pinned``: the artifact carries a safety pin and is never pruned;
- ``latest``: it is among the ``keep_latest`` newest artifacts (safety floor);
- ``hourly`` / ``daily`` / ``weekly`` / ``monthly``: it is the newest artifact
  in one of the N most recent UTC hours, days, ISO weeks or months that hold
  any artifact, where N is the matching policy count.

The safety floor and pins apply even when every GFS count is zero.  Before a
plan is returned, :func:`verify_plan` checks that no pinned or protected
artifact was marked for deletion and raises :class:`RetentionSafetyError` if
one was.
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
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use timezone-aware datetimes")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be a non-negative integer")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass
class RetentionPlan:
    keep: list[Artifact]
    prune: list[Artifact]
    reasons: dict[str, list[str]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


# Bucket key functions, applied to UTC timestamps.
_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    names = [artifact.name for artifact in artifacts]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate artifact names: {', '.join(duplicates)}")

    # Newest first; name breaks ties so identical input yields an identical plan.
    ordered = sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        remaining = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if remaining == 0:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket in seen:
                continue
            seen.add(bucket)
            reasons[artifact.name].append(tier)
            remaining -= 1

    keep = [artifact for artifact in ordered if reasons[artifact.name]]
    prune = [artifact for artifact in ordered if not reasons[artifact.name]]
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: why for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    keep_names = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"refusing to prune protected artifact {artifact.name!r}")
        if artifact.name in keep_names:
            raise RetentionSafetyError(f"artifact {artifact.name!r} is marked both keep and prune")
