"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into a keep set and a prune
set.  Every timestamp must be timezone-aware; it is normalised to UTC before
bucketing so artifacts produced on hosts in different zones compare correctly.

Each GFS tier walks the artifacts newest first and keeps the newest artifact of
each distinct bucket until it has kept ``count`` buckets:

- ``hourly``: UTC calendar hour;
- ``daily``: UTC calendar day;
- ``weekly``: ISO 8601 week (Monday to Sunday, UTC);
- ``monthly``: UTC calendar month.

Two safety rules apply regardless of the tier counts, even when all are zero:
pinned artifacts are always kept, and the newest ``keep_latest`` artifacts are
always kept.  The plan is verified before it is returned so that no pinned or
protected artifact can ever appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]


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


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]
    reclaimed_bytes: int


def _hour(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day(ts: datetime) -> Hashable:
    return ts.date()


def _week(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _month(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour),
    ("daily", _day),
    ("weekly", _week),
    ("monthly", _month),
)


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> None:
    for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
        if getattr(policy, field) < 0:
            raise ValueError(f"policy.{field} must be non-negative")
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")


def _select_buckets(
    ordered: Sequence[tuple[datetime, Artifact]],
    count: int,
    key: Callable[[datetime], Hashable],
) -> list[str]:
    selected: list[str] = []
    buckets: set[Hashable] = set()
    for ts, artifact in ordered:
        if len(buckets) >= count:
            break
        bucket = key(ts)
        if bucket not in buckets:
            buckets.add(bucket)
            selected.append(artifact.name)
    return selected


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact would be pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RuntimeError(f"protected artifact {artifact.name!r} marked for deletion")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Return the verified keep/prune plan for ``artifacts`` under ``policy``."""
    items = list(artifacts)
    _validate(items, policy)
    # Newest first; the name breaks timestamp ties so the plan is deterministic.
    ordered = sorted(((_utc(a), a) for a in items), key=lambda p: (p[0], p[1].name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for _, artifact in ordered:
        if artifact.pinned:
            mark(artifact.name, "pinned")
    for _, artifact in ordered[: policy.keep_latest]:
        mark(artifact.name, "latest")
    protected = frozenset(reasons)

    for tier, key in _TIERS:
        for name in _select_buckets(ordered, getattr(policy, tier), key):
            mark(name, tier)

    keep = tuple(a for _, a in ordered if a.name in reasons)
    prune = tuple(a for _, a in ordered if a.name not in reasons)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(r) for name, r in reasons.items()},
        protected=protected,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan)
    return plan
