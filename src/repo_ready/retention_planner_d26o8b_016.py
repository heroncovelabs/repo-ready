"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into keep and prune sets.  For each of
the hourly, daily, weekly and monthly granularities the newest artifact in each
of the most recent ``N`` distinct buckets is kept.  Buckets are computed in UTC
(weekly buckets use ISO weeks), so artifacts recorded with different offsets
for the same instant land in the same bucket.  Naive timestamps are rejected.

Two safety rules override the counts, even when every count is zero:

* pinned artifacts are always kept;
* the ``keep_latest`` newest artifacts form a safety floor and are always kept.

The finished plan is checked by ``verify_plan`` so a pinned or protected
artifact can never be marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per granularity plus a latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*_BUCKET_KEYS, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep, to prune, and why each is kept."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes or duplicate
    artifact names.
    """
    ordered = _validated_newest_first(artifacts)
    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")

    for granularity, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                mark(artifact, granularity)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise ``AssertionError`` if a pinned or latest-N artifact is pruned."""
    ordered = _validated_newest_first(artifacts)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    violations = sorted(a.name for a in plan.prune if a.name in protected)
    if violations:
        raise AssertionError(f"protected artifacts marked for deletion: {violations}")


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
    return sorted(items, key=lambda a: (-a.created_at.timestamp(), a.name))
