"""GFS (grandfather-father-son) retention planner for build artifacts.

Given timestamped artifacts and a :class:`RetentionPolicy`, :func:`plan_retention`
splits them into keep and prune sets.  Each tier (hourly, daily, weekly,
monthly) keeps the newest artifact in each of its most recent ``N`` UTC
buckets; weeks follow ISO-8601 (Monday start).

Two safety rules override the tiers and hold even when every tier count is
zero: pinned artifacts are always kept, and the newest ``keep_latest``
artifacts are always kept.  The finished plan is verified so that no pinned
or protected artifact can ever appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
TIERS = ("hourly", "daily", "weekly", "monthly")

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
    """A build artifact with a timezone-aware creation time and a size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Per-tier bucket counts plus the latest-N safety floor (at least 1)."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for tier in TIERS:
            value = getattr(self, tier)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{tier} must be a non-negative integer")
        latest = self.keep_latest
        if isinstance(latest, bool) or not isinstance(latest, int) or latest < 1:
            raise ValueError("keep_latest must be an integer of at least 1")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    ``reasons`` maps each kept artifact name to why it survived: ``"pinned"``,
    ``"latest"`` and/or the tier names whose bucket it represents.  Raises
    ``ValueError`` for naive timestamps, negative sizes or duplicate names.
    """
    ordered = _validated_newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for tier in TIERS:
        limit = getattr(policy, tier)
        bucket_key = _BUCKET_KEYS[tier]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a protected artifact.

    Protected artifacts are every pinned artifact and the newest
    ``policy.keep_latest`` artifacts.
    """
    ordered = _validated_newest_first(artifacts)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    violations = sorted(a.name for a in plan.prune if a.name in protected)
    if violations:
        raise RetentionSafetyError(
            "plan would delete protected artifacts: " + ", ".join(violations)
        )


def _validated_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    names: set[str] = set()
    for artifact in items:
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
    return sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
