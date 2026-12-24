"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

For each granularity with count ``N > 0`` the newest artifact in each of the
``N`` most recent non-empty buckets is kept.  Pinned artifacts and the newest
``min_latest`` artifacts are always kept, even when every count is zero.
All timestamps must be timezone-aware and are bucketed in UTC.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for invalid retention input."""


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
    reasons: dict[str, tuple[str, ...]]


def _count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{field} must be a non-negative integer")
    return value


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for a in artifacts:
        if not isinstance(a, Artifact):
            raise RetentionError("items must be Artifact instances")
        if not isinstance(a.name, str) or not a.name:
            raise RetentionError("artifact name must be a non-empty string")
        if a.name in seen:
            raise RetentionError("duplicate artifact name")
        seen.add(a.name)
        if not isinstance(a.created_at, datetime) or a.created_at.tzinfo is None \
                or a.created_at.utcoffset() is None:
            raise RetentionError("created_at must be a timezone-aware datetime")
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) \
                or a.size_bytes < 0:
            raise RetentionError("size_bytes must be a non-negative integer")
        if not isinstance(a.pinned, bool):
            raise RetentionError("pinned must be a bool")


def _bucket(kind: str, dt: datetime) -> tuple[int, ...]:
    if kind == "hourly":
        return (dt.year, dt.month, dt.day, dt.hour)
    if kind == "daily":
        return (dt.year, dt.month, dt.day)
    if kind == "weekly":
        iso = dt.isocalendar()
        return (iso[0], iso[1])
    return (dt.year, dt.month)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Classify artifacts into keep and prune sets."""
    policy = policy if policy is not None else RetentionPolicy()
    counts = {
        "hourly": _count(policy.hourly, "hourly"),
        "daily": _count(policy.daily, "daily"),
        "weekly": _count(policy.weekly, "weekly"),
        "monthly": _count(policy.monthly, "monthly"),
    }
    min_latest = _count(policy.min_latest, "min_latest")
    items = list(artifacts)
    _validate(items)

    # newest first; name as deterministic tie-breaker
    ordered = sorted(
        items,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")
    for a in ordered[:min_latest]:
        reasons[a.name].append("latest")

    for kind, n in counts.items():
        if n == 0:
            continue
        seen: set[tuple[int, ...]] = set()
        for a in ordered:
            b = _bucket(kind, a.created_at.astimezone(timezone.utc))
            if b in seen:
                continue
            if len(seen) >= n:
                break
            seen.add(b)
            reasons[a.name].append(kind)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    reclaimed = sum(a.size_bytes for a in prune)

    # safety verification
    for a in prune:
        if a.pinned or a in ordered[:min_latest]:
            raise RetentionError("protected artifact marked for deletion")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed,
        reasons={k: tuple(v) for k, v in reasons.items() if v},
    )
