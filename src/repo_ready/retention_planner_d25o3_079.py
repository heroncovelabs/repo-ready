"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so artifacts produced in different zones compare correctly.

Each GFS tier keeps the newest artifact from each of its ``N`` most recent
non-empty buckets:

- ``hourly``: UTC calendar hour;
- ``daily``: UTC calendar day;
- ``weekly``: ISO-8601 week (Monday to Sunday, UTC);
- ``monthly``: UTC calendar month.

Two safety rules apply on top of the tiers and hold even when every tier count
is zero: pinned artifacts are always kept, and the ``keep_latest`` newest
artifacts are always kept.  Before returning, the plan is verified so that no
pinned or protected artifact is ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention"]

_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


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
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]
    reclaimed_bytes: int


def _to_utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use a timezone-aware datetime")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} must have a non-negative integer size")


def _verify(plan: RetentionPlan) -> None:
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise AssertionError(f"protected artifact {artifact.name!r} was marked for deletion")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Return the keep/prune split for ``artifacts`` under ``policy``."""
    _validate(artifacts)
    stamped = sorted(((_to_utc(a), a) for a in artifacts), key=lambda pair: (pair[0], pair[1].name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in artifacts}

    for artifact in artifacts:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for _, artifact in stamped[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for ts, artifact in stamped:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(ts)
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    ordered = [artifact for _, artifact in stamped]
    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={a.name: tuple(reasons[a.name]) for a in keep},
        protected=frozenset(name for name, why in reasons.items() if "pinned" in why or "latest" in why),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    _verify(plan)
    return plan
