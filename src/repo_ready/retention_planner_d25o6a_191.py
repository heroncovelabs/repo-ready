"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into a keep set and a prune
set.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so that artifacts produced in different zones compare correctly.

For each granularity the newest artifact of every bucket is kept, walking from
newest to oldest until the configured number of buckets has been filled:

- ``hourly``: one artifact per UTC calendar hour;
- ``daily``: one artifact per UTC calendar day;
- ``weekly``: one artifact per ISO week (Monday to Sunday, UTC);
- ``monthly``: one artifact per UTC calendar month.

Two protections override the counts, so they hold even when every count is
zero:

- pinned artifacts are never pruned;
- the ``keep_latest`` newest artifacts form a safety floor and are never pruned.

The resulting :class:`RetentionPlan` reports the bytes reclaimed by pruning and
is checked by :func:`verify_plan` before it is returned, so a plan that would
delete a pinned or protected artifact is never handed to the caller.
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

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per granularity plus the latest-N floor."""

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
    """Outcome of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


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


def _to_utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use a timezone-aware datetime")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} must have a non-negative integer size_bytes")


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if the plan prunes a pinned or protected artifact."""
    names = [artifact.name for artifact in plan.keep + plan.prune]
    if len(names) != len(set(names)):
        raise ValueError("an artifact appears in both keep and prune sets")
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} is marked for deletion")
        if artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    moments = {artifact.name: _to_utc(artifact) for artifact in artifacts}
    ordered = sorted(artifacts, key=lambda artifact: (moments[artifact.name], artifact.name), reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for label, bucket_key in _BUCKETS:
        limit = getattr(policy, label)
        filled: set[Hashable] = set()
        for artifact in ordered:
            if len(filled) >= limit:
                break
            key = bucket_key(moments[artifact.name])
            if key not in filled:
                filled.add(key)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan
