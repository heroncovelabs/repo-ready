"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are bucketed by UTC hour, day, ISO week, and month.  For each
granularity the newest artifact in each of the most recent ``N`` buckets is
kept, where ``N`` is the configured count for that granularity.  Independently
of those counts, pinned artifacts and the newest ``keep_latest`` artifacts are
always protected, so a policy with every count set to zero still never deletes
them.

``plan_retention`` returns a :class:`RetentionPlan` listing the keep and prune
sets, the reasons each artifact is kept, and the bytes reclaimed by pruning.
Every plan is checked with :func:`verify_plan` before it is returned.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"
HOURLY = "hourly"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    HOURLY: lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    DAILY: lambda ts: ts.date(),
    WEEKLY: lambda ts: ts.isocalendar()[:2],
    MONTHLY: lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly/daily/weekly/monthly buckets to keep, plus a safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (HOURLY, DAILY, WEEKLY, MONTHLY, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    def count(self, granularity: str) -> int:
        return getattr(self, granularity)


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def protected(self) -> frozenset[str]:
        """Names of artifacts kept because they are pinned or in the latest-N floor."""
        return frozenset(
            name for name, why in self.reasons.items() if PINNED in why or LATEST in why
        )

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes, or duplicate names.
    """
    ordered = _validated_newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for granularity, bucket_key in _BUCKET_KEYS.items():
        limit = policy.count(granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(granularity)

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
    """Raise ``ValueError`` if ``plan`` would delete a pinned or latest-N artifact.

    Also checks that keep and prune partition ``artifacts`` exactly.
    """
    ordered = _validated_newest_first(artifacts)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])

    kept = {a.name for a in plan.keep}
    pruned = {a.name for a in plan.prune}
    if kept & pruned:
        raise ValueError("an artifact is both kept and pruned")
    if kept | pruned != {a.name for a in ordered}:
        raise ValueError("plan does not cover exactly the given artifacts")
    violations = sorted(protected & pruned)
    if violations:
        raise ValueError(f"protected artifacts marked for deletion: {', '.join(violations)}")


def _validated_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    names: set[str] = set()
    for artifact in items:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
    return sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)
