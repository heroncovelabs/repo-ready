"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  All timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.

For each granularity (hourly, daily, weekly, monthly) the newest artifact of
each of the ``N`` most recent buckets is kept.  Buckets are UTC calendar
hours, UTC dates, ISO weeks (Monday start) and UTC calendar months.

Two safety rules always win over the GFS counts, even when every count is
zero:

- pinned artifacts are never pruned;
- the ``keep_latest`` newest artifacts are never pruned.

The plan reports the bytes reclaimed by pruning and is verified before it is
returned: a plan that would delete a pinned or protected artifact raises
:class:`RetentionSafetyError` instead of being handed to the caller.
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
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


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
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_RULES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        moment = artifact.created_at
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")


def _verify(plan: RetentionPlan) -> None:
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"plan would delete protected artifact {artifact.name!r}"
            )


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    # Newest first; the name breaks ties so equal timestamps plan deterministically.
    ordered = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
    protected = frozenset(reasons)

    for rule, bucket_key in _RULES:
        limit = getattr(policy, rule)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                reasons.setdefault(artifact.name, []).append(rule)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    _verify(plan)
    return plan
