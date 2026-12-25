"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each of the
hourly, daily, weekly (ISO week) and monthly granularities, the newest
artifact in each of the most recent ``N`` buckets that contain artifacts is
kept.  Buckets are computed in UTC, so timestamps must be timezone-aware;
naive datetimes are rejected rather than guessed.

Two safety rules apply regardless of the GFS counts, even when all of them are
zero: pinned artifacts are always kept, and the ``keep_latest`` newest
artifacts form a safety floor that is never pruned.  Every plan is checked by
``verify_plan`` before it is returned, so a pinned or protected artifact can
never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionSafetyError(Exception):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per granularity plus the latest-N safety floor."""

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


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep, to prune, and why each is kept."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name} size_bytes must be non-negative")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, duplicate names or invalid
    sizes.  Keep and prune are both ordered newest first.
    """
    items = list(artifacts)
    _validate(items)
    newest_first = sorted(
        items,
        key=lambda artifact: (artifact.created_at.astimezone(timezone.utc), artifact.name),
        reverse=True,
    )

    reasons: dict[str, list[str]] = {}
    protected: set[str] = set()
    for artifact in newest_first:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
            protected.add(artifact.name)
    for artifact in newest_first[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
        protected.add(artifact.name)

    for label, bucket_key in _GRANULARITIES:
        count = getattr(policy, label)
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= count:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in buckets:
                buckets.add(key)
                reasons.setdefault(artifact.name, []).append(label)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        protected=frozenset(protected),
        reasons={name: tuple(labels) for name, labels in reasons.items()},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` would delete a protected artifact.

    Also checks that keep and prune are disjoint.
    """
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact marked for deletion: {artifact.name}")
        if artifact.name in kept:
            raise RetentionSafetyError(f"artifact both kept and pruned: {artifact.name}")
