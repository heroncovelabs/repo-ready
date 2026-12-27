"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into *keep* and *prune* sets.  Artifacts
are walked newest first and each tier keeps the newest artifact of each of its
most recent buckets:

- ``hourly``: one artifact per UTC hour, for the newest ``hourly`` hours;
- ``daily``: one per UTC calendar day;
- ``weekly``: one per ISO week (Monday 00:00 UTC starts a new week);
- ``monthly``: one per UTC calendar month.

Two protections apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the newest ``keep_latest`` artifacts (the safety floor) are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.  Every plan is
checked by ``verify_plan`` before it is returned, so a pinned or protected
artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

_BUCKET_KEYS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: tuple(ts.isocalendar())[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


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
        for name in (*_BUCKET_KEYS, "keep_latest"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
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


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {artifact.size_bytes!r}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, tier)
        buckets: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``AssertionError`` if a pinned or protected artifact would be pruned."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise AssertionError(f"protected artifact {artifact.name!r} marked for deletion")
        if artifact.name in kept:
            raise AssertionError(f"artifact {artifact.name!r} is both kept and pruned")
