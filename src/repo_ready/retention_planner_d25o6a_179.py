"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifact mappings and a
:class:`RetentionPolicy`.  Each artifact is a mapping shaped like::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``created_at`` must be timezone-aware; it is converted to UTC before bucketing.
``pinned`` is optional and defaults to ``False``.

Retention works GFS-style (grandfather-father-son).  Artifacts are visited
newest first, and the newest artifact of each of the first ``hourly`` UTC
hours, ``daily`` UTC days, ``weekly`` ISO weeks (Monday start) and ``monthly``
UTC months is kept.  The newest ``min_latest`` artifacts are always kept as a
safety floor, and pinned artifacts are always kept.  Everything else is marked
for pruning.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``reclaimed_bytes`` (total size of the pruned artifacts) and ``reasons`` (a
mapping from each kept name to the list of reasons it was kept, drawn from
``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly``, ``monthly``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "RetentionPolicy", "plan_retention"]

_REASON_ORDER = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")
_COUNT_FIELDS = ("hourly", "daily", "weekly", "monthly", "min_latest")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field in _COUNT_FIELDS:
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an int")
            if value < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class Artifact:
    """A validated artifact with its timestamp normalized to UTC."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool


def plan_retention(artifacts: Any, policy: RetentionPolicy | None = None) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under ``policy``.

    Raises ``TypeError`` for wrongly typed input and ``ValueError`` for empty
    or duplicate names, naive timestamps and negative sizes.
    """
    if policy is None:
        policy = RetentionPolicy()
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    parsed = _artifacts(artifacts)

    ordered = sorted(parsed, key=lambda item: (item.created_at, item.name), reverse=True)
    reasons: dict[str, set[str]] = {item.name: set() for item in ordered}

    for item in ordered:
        if item.pinned:
            reasons[item.name].add("pinned")
    for item in ordered[: policy.min_latest]:
        reasons[item.name].add("latest")

    tiers: tuple[tuple[str, int, Callable[[datetime], Any]], ...] = (
        ("hourly", policy.hourly, _hour_key),
        ("daily", policy.daily, _day_key),
        ("weekly", policy.weekly, _week_key),
        ("monthly", policy.monthly, _month_key),
    )
    for tier, count, key in tiers:
        seen: set[Any] = set()
        for item in ordered:
            if len(seen) >= count:
                break
            bucket = key(item.created_at)
            if bucket in seen:
                continue
            seen.add(bucket)
            reasons[item.name].add(tier)

    keep = [item for item in ordered if reasons[item.name]]
    prune = [item for item in ordered if not reasons[item.name]]
    return {
        "keep": [item.name for item in keep],
        "prune": [item.name for item in prune],
        "reclaimed_bytes": sum(item.size_bytes for item in prune),
        "reasons": {
            item.name: [reason for reason in _REASON_ORDER if reason in reasons[item.name]]
            for item in keep
        },
    }


def _hour_key(moment: datetime) -> tuple[int, int, int, int]:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> tuple[int, int, int]:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_key(moment: datetime) -> tuple[int, int]:
    return (moment.year, moment.month)


def _artifacts(artifacts: Any) -> list[Artifact]:
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    parsed = [_artifact(entry) for entry in artifacts]
    names = [item.name for item in parsed]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    return parsed


def _artifact(entry: Any) -> Artifact:
    if not isinstance(entry, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    created_at = entry.get("created_at")
    if not isinstance(created_at, datetime):
        raise TypeError(f"{name}: created_at must be a datetime")
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError(f"{name}: created_at must be timezone-aware")
    size_bytes = entry.get("size_bytes")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int):
        raise TypeError(f"{name}: size_bytes must be an int")
    if size_bytes < 0:
        raise ValueError(f"{name}: size_bytes must be non-negative")
    pinned = entry.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"{name}: pinned must be a bool")
    return Artifact(
        name=name.strip(),
        created_at=created_at.astimezone(timezone.utc),
        size_bytes=size_bytes,
        pinned=pinned,
    )
