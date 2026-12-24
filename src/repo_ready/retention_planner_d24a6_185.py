"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Given a set of artifacts and a :class:`RetentionPolicy`, :func:`plan_retention`
splits them into keep and prune sets.  For each granularity (hourly, daily,
weekly, monthly) the newest artifact of each of the ``N`` most recent distinct
UTC buckets is kept.  Weeks are ISO-8601 weeks (Monday to Sunday).

Two safety rules always win over the GFS counts, even when every count is zero:

* artifacts marked ``pinned`` are never pruned;
* the newest ``keep_latest`` artifacts form a safety floor and are never pruned.

Timestamps must be timezone-aware; they are normalized to UTC before bucketing
so the same instant expressed in different offsets lands in the same bucket.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a creation time and size."""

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
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes, or duplicate
    names.  The returned plan has already passed :func:`verify_plan`.
    """
    ordered = sorted(_validated(artifacts), key=lambda a: (_utc(a), a.name), reverse=True)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    protected = frozenset(name for name, why in reasons.items() if why)

    for label, bucket_of in _BUCKETS:
        limit = getattr(policy, label)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if any pinned or protected artifact is marked for deletion."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} marked for deletion")


def _validated(artifacts: Iterable[Artifact]) -> list[Artifact]:
    result: list[Artifact] = []
    names: set[str] = set()
    for artifact in artifacts:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
        result.append(artifact)
    return result


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)
