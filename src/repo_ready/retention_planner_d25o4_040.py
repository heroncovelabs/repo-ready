"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into a keep set and a prune
set.  For each granularity (hourly, daily, weekly, monthly) the newest
artifact of each of the ``N`` most recent UTC buckets is kept, where ``N`` is
the policy count for that granularity.  Buckets are:

- hourly: calendar hour in UTC;
- daily: calendar date in UTC;
- weekly: ISO year and ISO week (Monday start) in UTC;
- monthly: calendar year and month in UTC.

Two safety rules apply regardless of the counts, even when they are all zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

Timestamps must be timezone-aware; they are normalized to UTC before
bucketing so the same instant always lands in the same bucket.  The plan
reports the bytes reclaimed by pruning and is checked by :func:`verify_plan`
so that no pinned or protected artifact is ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

REASON_PINNED = "pinned"
REASON_LATEST = "latest"

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    timestamp: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per granularity, plus the latest-N floor."""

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
    """Outcome of :func:`plan_retention`; both lists are sorted newest first."""

    keep: list[Artifact]
    prune: list[Artifact]
    reasons: dict[str, list[str]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    timestamp = artifact.timestamp
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return timestamp.astimezone(UTC)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size_bytes")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=_utc, reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, REASON_LATEST)
    protected = frozenset(reasons)

    for granularity, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, granularity)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                mark(artifact, granularity)

    plan = RetentionPlan(
        keep=[a for a in ordered if a.name in reasons],
        prune=[a for a in ordered if a.name not in reasons],
        reasons=reasons,
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``AssertionError`` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise AssertionError(f"protected artifact {artifact.name!r} marked for deletion")
