"""Plan which timestamped build artifacts to keep under GFS retention.

GFS means grandfather-father-son: keep the newest artifact of each of the most
recent ``hourly`` hours, ``daily`` days, ``weekly`` ISO weeks and ``monthly``
months, plus a floor of the ``min_latest`` newest artifacts.  Every artifact
with ``pinned=True`` is always kept.

All timestamps are compared in UTC, so timezone-aware datetimes from any
offset are bucketed by the instant they denote.  Pinned artifacts are kept
without consuming a bucket slot.  Each kept artifact reports the reasons it
was kept: ``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly`` or
``monthly``.

``plan_retention`` returns a mapping with:

- ``keep`` / ``prune``: artifact names, newest first;
- ``kept_bytes`` / ``reclaimed_bytes``: sums of sizes in each set;
- ``reasons``: mapping of each kept name to its sorted list of reasons.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "plan_retention"]

_BUCKET_KINDS = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be a timezone-aware ``datetime``; ``size_bytes`` is a
    non-negative integer; ``pinned`` marks an artifact that must never be pruned.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"created_at for {self.name!r} must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"created_at for {self.name!r} must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"size_bytes for {self.name!r} must be an integer")
        if self.size_bytes < 0:
            raise ValueError(f"size_bytes for {self.name!r} must be non-negative")
        if not isinstance(self.pinned, bool):
            raise TypeError(f"pinned for {self.name!r} must be a bool")


def plan_retention(
    artifacts: Sequence[Artifact],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 1,
) -> dict[str, Any]:
    """Split ``artifacts`` into keep and prune sets under GFS retention.

    ``hourly``, ``daily``, ``weekly`` and ``monthly`` are the number of most
    recent buckets of each kind to keep; ``min_latest`` is the number of newest
    artifacts always kept.  Raises ``TypeError`` for wrong types and
    ``ValueError`` for negative counts, naive timestamps or duplicate names.
    """
    if not isinstance(artifacts, Sequence) or isinstance(artifacts, (str, bytes)):
        raise TypeError("artifacts must be a sequence of Artifact")
    items = list(artifacts)
    for item in items:
        if not isinstance(item, Artifact):
            raise TypeError("artifacts must contain only Artifact instances")
    counts = {
        "hourly": _count(hourly, "hourly"),
        "daily": _count(daily, "daily"),
        "weekly": _count(weekly, "weekly"),
        "monthly": _count(monthly, "monthly"),
    }
    floor = _count(min_latest, "min_latest")

    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    utc = {artifact.name: artifact.created_at.astimezone(timezone.utc) for artifact in items}
    ordered = sorted(items, key=lambda a: (utc[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[:floor]:
        reasons[artifact.name].append("latest")

    unpinned = [artifact for artifact in ordered if not artifact.pinned]
    for kind in _BUCKET_KINDS:
        if counts[kind] == 0:
            continue
        newest_per_bucket: dict[tuple[int, ...], Artifact] = {}
        for artifact in unpinned:
            newest_per_bucket.setdefault(_bucket_key(kind, utc[artifact.name]), artifact)
        for key in sorted(newest_per_bucket, reverse=True)[: counts[kind]]:
            reasons[newest_per_bucket[key].name].append(kind)

    keep = [a for a in ordered if reasons[a.name]]
    prune = [a for a in ordered if not reasons[a.name]]
    return {
        "keep": [a.name for a in keep],
        "prune": [a.name for a in prune],
        "kept_bytes": sum(a.size_bytes for a in keep),
        "reclaimed_bytes": sum(a.size_bytes for a in prune),
        "reasons": {a.name: sorted(reasons[a.name]) for a in keep},
    }


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def _bucket_key(kind: str, moment: datetime) -> tuple[int, ...]:
    if kind == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if kind == "daily":
        return (moment.year, moment.month, moment.day)
    if kind == "weekly":
        iso_year, iso_week, _ = moment.isocalendar()
        return (iso_year, iso_week)
    return (moment.year, moment.month)
