"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` classifies :class:`Artifact` records into ``keep`` and
``prune`` sets.  GFS (grandfather-father-son) tiers keep the newest artifact
in each of the most recent ``N`` distinct buckets:

- ``hourly``: UTC calendar hour;
- ``daily``: UTC calendar day;
- ``weekly``: ISO week (UTC);
- ``monthly``: UTC calendar month.

Buckets are counted newest first and each tier is evaluated independently.
Two protections apply regardless of tier counts, including zero counts:

- every ``pinned`` artifact is kept;
- the ``min_latest`` newest artifacts are kept (safety floor).

Every decision is recorded in ``reasons`` (``pinned``, ``latest``,
``hourly``, ``daily``, ``weekly`` or ``monthly``; the first applicable reason
in that order wins).  ``reclaimed_bytes`` is the total size of the pruned
artifacts.  Malformed inputs raise ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]

TIERS = ("hourly", "daily", "weekly", "monthly")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"created_at of {self.name!r} must be timezone-aware")
        if not _is_int(self.size_bytes):
            raise TypeError("size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must not be negative")
        if not isinstance(self.pinned, bool):
            raise TypeError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of distinct buckets to keep per tier plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for field_name in (*TIERS, "min_latest"):
            value = getattr(self, field_name)
            if not _is_int(value):
                raise TypeError(f"{field_name} must be an integer")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of a retention plan; ``keep`` and ``prune`` are newest first."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reasons: dict[str, str]
    reclaimed_bytes: int
    protected: tuple[str, ...]


def _bucket(tier: str, ts: datetime) -> tuple[int, ...]:
    if tier == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if tier == "daily":
        return (ts.year, ts.month, ts.day)
    if tier == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    return (ts.year, ts.month)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``TypeError`` for wrong element or policy types, ``ValueError`` for
    duplicate artifact names, and whatever the dataclasses raise for invalid
    values.
    """
    items = list(artifacts)
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    for item in items:
        if not isinstance(item, Artifact):
            raise TypeError("artifacts must be Artifact instances")
    names = [item.name for item in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    def utc(item: Artifact) -> datetime:
        return item.created_at.astimezone(timezone.utc)

    ordered = sorted(items, key=lambda item: (utc(item), item.name), reverse=True)
    reasons: dict[str, str] = {}

    for item in ordered:
        if item.pinned:
            reasons.setdefault(item.name, "pinned")
    for item in ordered[: policy.min_latest]:
        reasons.setdefault(item.name, "latest")

    for tier in TIERS:
        limit = getattr(policy, tier)
        if limit == 0:
            continue
        seen: set[tuple[int, ...]] = set()
        for item in ordered:
            key = _bucket(tier, utc(item))
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen.add(key)
            reasons.setdefault(item.name, tier)

    keep = tuple(item.name for item in ordered if item.name in reasons)
    prune = tuple(item.name for item in ordered if item.name not in reasons)
    protected_names = {item.name for item in items if item.pinned}
    protected_names.update(item.name for item in ordered[: policy.min_latest])
    if protected_names.intersection(prune):
        raise RuntimeError("protected artifact selected for pruning")

    sizes = {item.name: item.size_bytes for item in items}
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: reasons[name] for name in keep},
        reclaimed_bytes=sum(sizes[name] for name in prune),
        protected=tuple(item.name for item in ordered if item.name in protected_names),
    )
