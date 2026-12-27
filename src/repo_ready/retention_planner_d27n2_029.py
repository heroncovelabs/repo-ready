"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies :class:`Artifact` records into a ``keep`` and a
``prune`` set using grandfather-father-son rules:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` give how many of the most
  recent UTC buckets (hour, day, ISO week, calendar month) keep their newest
  artifact;
- ``latest`` is a safety floor: the newest N artifacts are always kept, even
  when every retention count is zero;
- pinned artifacts are always kept.

Timestamps must be timezone-aware; they are compared in UTC.  Artifact names
identify artifacts and must be unique.  ``reclaimed_bytes`` is the sum of the
sizes of the pruned artifacts.  Pinned and floor-protected artifacts can never
appear in ``prune``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    """A build artifact: ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPlan:
    """``keep`` and ``prune`` are sorted newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int


_BUCKETS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar()[:2]),
    "monthly": lambda t: (t.year, t.month),
}


def _validate_count(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _utc(artifact: Artifact) -> datetime:
    value = artifact.created_at
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{artifact.name!r}: created_at must be timezone-aware")
    return value.astimezone(timezone.utc)


def plan_retention(
    artifacts: Iterable[Artifact],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under GFS retention.

    Raises ``ValueError`` for negative or non-integer counts, naive
    timestamps, negative sizes, or duplicate names.
    """
    counts = {"hourly": hourly, "daily": daily, "weekly": weekly, "monthly": monthly}
    for label, value in counts.items():
        _validate_count(label, value)
    _validate_count("latest", latest)

    items = list(artifacts)
    names: set[str] = set()
    for artifact in items:
        if not isinstance(artifact.name, str) or not artifact.name:
            raise ValueError("artifact name must be a non-empty string")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"{artifact.name!r}: size_bytes must be a non-negative integer")

    # Newest first; the name breaks ties so the result is deterministic.
    ordered = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    keep: set[str] = {a.name for a in ordered[:latest]}
    keep.update(a.name for a in ordered if a.pinned)

    for label, value in counts.items():
        if value == 0:
            continue
        bucket_of = _BUCKETS[label]
        newest_in_bucket: dict[tuple[int, ...], Artifact] = {}
        for artifact in ordered:
            newest_in_bucket.setdefault(bucket_of(_utc(artifact)), artifact)
        for key in sorted(newest_in_bucket, reverse=True)[:value]:
            keep.add(newest_in_bucket[key].name)

    kept = tuple(a for a in ordered if a.name in keep)
    pruned = tuple(a for a in ordered if a.name not in keep)
    return RetentionPlan(
        keep=kept,
        prune=pruned,
        reclaimed_bytes=sum(a.size_bytes for a in pruned),
    )
