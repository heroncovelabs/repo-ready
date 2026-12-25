"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.

For each granularity (hourly, daily, weekly, monthly) artifacts are walked
newest first and the newest artifact in each distinct bucket is kept until the
configured number of buckets has been filled.  Weeks are ISO weeks (Monday to
Sunday, UTC).  Independently of those counts, two safety rules always apply:

- every artifact with ``pinned=True`` is kept;
- the newest ``keep_latest`` artifacts are kept (the safety floor).

After planning, :func:`verify_plan` recomputes the protected set and raises
:class:`RetentionSafetyError` if any pinned or floor-protected artifact was
scheduled for deletion, so a bug can never silently delete them.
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
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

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
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _newest_first(artifacts: Sequence[Artifact]) -> list[Artifact]:
    return sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)


def _protected_names(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> set[str]:
    ordered = _newest_first(artifacts)
    names = {artifact.name for artifact in ordered[: policy.keep_latest]}
    names.update(artifact.name for artifact in artifacts if artifact.pinned)
    return names


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = _newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")

    for label, bucket_key in _BUCKETS:
        limit = getattr(policy, label)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, artifacts, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Sequence[Artifact], policy: RetentionPolicy) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` deletes a protected artifact."""
    pruned = {artifact.name for artifact in plan.prune}
    violations = sorted(pruned & _protected_names(artifacts, policy))
    if violations:
        raise RetentionSafetyError(f"plan prunes protected artifacts: {', '.join(violations)}")
    if len(plan.keep) + len(plan.prune) != len(artifacts):
        raise RetentionSafetyError("plan does not account for every artifact exactly once")
