"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into keep and prune sets:

- every pinned artifact is kept;
- the newest ``keep_latest`` artifacts are kept as a safety floor;
- for each tier (hourly, daily, weekly, monthly) the newest artifact of each
  of the most recent ``N`` distinct UTC buckets is kept.

Weekly buckets use ISO weeks (Monday to Sunday).  Timestamps must be
timezone-aware; they are normalised to UTC before bucketing, so the same
instant always lands in the same bucket whatever offset it was recorded in.
The resulting plan is checked so that no pinned or protected artifact can
ever end up in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]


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


_BUCKETS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: tuple(ts.isocalendar())[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use timezone-aware datetimes")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {artifact.size_bytes!r}")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=_utc, reverse=True)

    reasons: dict[str, list[str]] = {}
    protected: set[str] = set()

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
            protected.add(artifact.name)
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
        protected.add(artifact.name)

    for tier, bucket_of in _BUCKETS.items():
        limit = getattr(policy, tier)
        buckets: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons.setdefault(artifact.name, []).append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(tiers) for name, tiers in reasons.items()},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for pruning."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")
