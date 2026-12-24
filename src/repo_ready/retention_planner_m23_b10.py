"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

Artifacts are bucketed in UTC.  For each granularity the newest artifact of
each of the most recent ``N`` non-empty buckets is kept.  Pinned artifacts and
the ``min_latest`` newest artifacts are always kept, even when all counts are
zero.  Invalid input raises :class:`RetentionError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for invalid artifacts, policy or plan."""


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
    min_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _check_count(label: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


def _validate_policy(policy: RetentionPolicy) -> None:
    if not isinstance(policy, RetentionPolicy):
        raise RetentionError("policy must be a RetentionPolicy")
    for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        _check_count(label, getattr(policy, label))


def _validate_artifact(a: object) -> None:
    if not isinstance(a, Artifact):
        raise RetentionError("artifacts must be Artifact instances")
    if not isinstance(a.name, str) or not a.name:
        raise RetentionError("artifact name must be a non-empty string")
    if (
        not isinstance(a.created_at, datetime)
        or a.created_at.tzinfo is None
        or a.created_at.utcoffset() is None
    ):
        raise RetentionError(f"artifact {a.name!r} needs a timezone-aware timestamp")
    if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
        raise RetentionError(f"artifact {a.name!r} size_bytes must be a non-negative integer")
    if not isinstance(a.pinned, bool):
        raise RetentionError(f"artifact {a.name!r} pinned must be a bool")


def _bucket(kind: str, ts: datetime) -> tuple[int, ...]:
    u = ts.astimezone(timezone.utc)
    if kind == "hourly":
        return (u.year, u.month, u.day, u.hour)
    if kind == "daily":
        return (u.year, u.month, u.day)
    if kind == "weekly":
        iso = u.isocalendar()
        return (iso[0], iso[1])
    return (u.year, u.month)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets and total reclaimed bytes."""
    _validate_policy(policy)
    items = list(artifacts)
    for a in items:
        _validate_artifact(a)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    for a in ordered:
        if a.pinned:
            mark(a, "pinned")
    for a in ordered[: policy.min_latest]:
        mark(a, "latest")
    for kind in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, kind)
        seen: set[tuple[int, ...]] = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            b = _bucket(kind, a.created_at)
            if b not in seen:
                seen.add(b)
                mark(a, kind)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={k: tuple(v) for k, v in reasons.items()},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise if a pinned or latest-N protected artifact is marked for deletion."""
    _validate_policy(policy)
    for a in plan.prune:
        if a.pinned:
            raise RetentionError(f"pinned artifact {a.name!r} marked for deletion")
    everything = sorted(
        plan.keep + plan.prune,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )
    pruned = {a.name for a in plan.prune}
    for a in everything[: policy.min_latest]:
        if a.name in pruned:
            raise RetentionError(f"protected latest artifact {a.name!r} marked for deletion")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionError("reclaimed_bytes does not match pruned artifacts")
