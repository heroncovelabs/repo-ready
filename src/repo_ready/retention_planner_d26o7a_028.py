"""Grandfather-father-son (GFS) retention planner for timestamped artifacts.

``plan_retention`` splits build artifacts into a keep set and a prune set.
Retention is computed in UTC over four calendar granularities:

- ``hourly``: the newest artifact in each of the most recent N UTC hours;
- ``daily``: the newest artifact in each of the most recent N UTC days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks;
- ``monthly``: the newest artifact in each of the most recent N UTC months.

The keep set is the union of those buckets, the ``min_latest`` newest
artifacts (a safety floor), and every pinned artifact.  Pinned artifacts and
the safety floor are preserved regardless of the retention counts, so passing
zero for every count still keeps them.  Timestamps must be timezone-aware.
Naive timestamps are rejected rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Hashable

__all__ = ["Artifact", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware.  ``size_bytes`` is the on-disk size
    that pruning would reclaim.  ``pinned`` artifacts are never pruned.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted newest first.  ``reclaimed_bytes`` is the
    total size of the artifacts in ``prune``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int


def _bucket(moment: datetime, granularity: str) -> Hashable:
    if granularity == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if granularity == "daily":
        return (moment.year, moment.month, moment.day)
    if granularity == "weekly":
        iso = moment.isocalendar()
        return (iso[0], iso[1])
    return (moment.year, moment.month)


def _validate_count(label: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise ValueError(f"{label} must be >= 0")


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 0,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under GFS retention.

    Raises ``TypeError`` for non-int counts, ``ValueError`` for negative counts,
    duplicate names, negative sizes, or naive (timezone-unaware) timestamps.
    """
    for label, value in (
        ("hourly", hourly),
        ("daily", daily),
        ("weekly", weekly),
        ("monthly", monthly),
        ("min_latest", min_latest),
    ):
        _validate_count(label, value)

    seen_names: set[str] = set()
    for artifact in artifacts:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in seen_names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen_names.add(artifact.name)

    ordered = sorted(
        artifacts,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )
    utc_times = {a.name: a.created_at.astimezone(timezone.utc) for a in ordered}

    keep_names: set[str] = {a.name for a in ordered if a.pinned}
    keep_names.update(a.name for a in ordered[:min_latest])

    for granularity, count in (
        ("hourly", hourly),
        ("daily", daily),
        ("weekly", weekly),
        ("monthly", monthly),
    ):
        if count == 0:
            continue
        buckets: set[Hashable] = set()
        for artifact in ordered:
            key = _bucket(utc_times[artifact.name], granularity)
            if key in buckets:
                continue
            if len(buckets) >= count:
                break
            buckets.add(key)
            keep_names.add(artifact.name)

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)

    if any(a.pinned for a in prune):
        raise RuntimeError("internal error: pinned artifact selected for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
