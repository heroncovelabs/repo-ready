"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Every timestamp must be timezone-aware; it is normalised to UTC before
bucketing so that artifacts recorded in different offsets land in the same
hour, day, ISO week or month.

For each tier (hourly, daily, weekly, monthly) the newest artifact in each of
the ``N`` most recent non-empty buckets is kept.  Independently of the tiers:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts form a safety floor and are always kept,
  even when every tier count is zero.

The plan records why each artifact was kept, the total bytes reclaimed by the
prune set, and is checked by :func:`verify_plan` so that no pinned or
protected artifact can ever be marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a unique name, creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier plus the latest-N safety floor."""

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


@dataclass
class RetentionPlan:
    """Result of :func:`plan_retention`; ``keep`` and ``prune`` are newest first."""

    keep: list[Artifact]
    prune: list[Artifact]
    reasons: dict[str, list[str]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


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
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {artifact.size_bytes!r}")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    stamped = sorted(((_utc(a), a) for a in artifacts), key=lambda pair: (pair[0], pair[1].name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    protected: set[str] = set()
    for _, artifact in stamped:
        if artifact.pinned:
            mark(artifact, "pinned")
            protected.add(artifact.name)
    for _, artifact in stamped[: policy.keep_latest]:
        mark(artifact, "latest")
        protected.add(artifact.name)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen_buckets: set[Hashable] = set()
        for ts, artifact in stamped:
            if len(seen_buckets) >= limit:
                break
            bucket = bucket_of(ts)
            if bucket not in seen_buckets:
                seen_buckets.add(bucket)
                mark(artifact, tier)

    keep = [a for _, a in stamped if a.name in reasons]
    prune = [a for _, a in stamped if a.name not in reasons]
    plan = RetentionPlan(keep=keep, prune=prune, reasons=reasons, protected=frozenset(protected))
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``AssertionError`` if a pinned or protected artifact is set for pruning."""
    kept = {a.name for a in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise AssertionError(f"protected artifact {artifact.name!r} is marked for deletion")
        if artifact.name in kept:
            raise AssertionError(f"artifact {artifact.name!r} is both kept and pruned")
