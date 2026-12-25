"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifacts and a :class:`RetentionPolicy`.
Each artifact is a mapping shaped like::

    {"name": "build-2024-05-01T10-00Z", "created_at": datetime(..., tzinfo=UTC),
     "size_bytes": 1048576, "pinned": False}

``created_at`` must be timezone-aware; it is converted to UTC before bucketing.
``pinned`` is optional and defaults to false.

Retention works in the grandfather-father-son style.  Artifacts are visited
newest first and, for each granularity, the newest artifact of each of the
most recent ``hourly``/``daily``/``weekly``/``monthly`` UTC periods is kept.
Independently, the ``min_latest`` newest artifacts are always kept (safety
floor) and every pinned artifact is always kept.  Nothing protected is ever
marked for pruning.

The result holds ``keep`` and ``prune`` (lists of artifact names, each sorted
newest first), ``reclaimed_bytes`` (sum of sizes marked for pruning) and
``kept_bytes``.  Malformed input raises ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["RetentionPolicy", "plan_retention"]


@dataclass(frozen=True)
class RetentionPolicy:
    """How many periods to keep per granularity plus the always-kept floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{field} must be >= 0, got {value}")


def plan_retention(artifacts: Any, policy: RetentionPolicy) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under ``policy``.

    Raises ``TypeError`` for a non-sequence input, a non-mapping artifact, a
    non-``RetentionPolicy`` policy or a wrongly typed field; ``ValueError`` for
    a missing or duplicate name, a naive timestamp, or a negative size.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")

    items = [_artifact(entry) for entry in artifacts]
    names = [item["name"] for item in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    items.sort(key=lambda item: (item["created_at"], item["name"]), reverse=True)

    kept: set[str] = set()
    for index, item in enumerate(items):
        if index < policy.min_latest or item["pinned"]:
            kept.add(item["name"])

    granularities = (
        (policy.hourly, _hour_key),
        (policy.daily, _day_key),
        (policy.weekly, _week_key),
        (policy.monthly, _month_key),
    )
    for count, key_of in granularities:
        if count == 0:
            continue
        periods: set[tuple[int, ...]] = set()
        for item in items:
            key = key_of(item["created_at"])
            if key in periods:
                continue
            if len(periods) >= count:
                break
            periods.add(key)
            kept.add(item["name"])

    keep = [item["name"] for item in items if item["name"] in kept]
    prune = [item for item in items if item["name"] not in kept]
    return {
        "keep": keep,
        "prune": [item["name"] for item in prune],
        "reclaimed_bytes": sum(item["size_bytes"] for item in prune),
        "kept_bytes": sum(item["size_bytes"] for item in items if item["name"] in kept),
    }


def _artifact(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    created = entry.get("created_at")
    if not isinstance(created, datetime):
        raise TypeError(f"artifact {name!r} created_at must be a datetime")
    if created.tzinfo is None or created.utcoffset() is None:
        raise ValueError(f"artifact {name!r} created_at must be timezone-aware")
    size = entry.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"artifact {name!r} size_bytes must be an int")
    if size < 0:
        raise ValueError(f"artifact {name!r} size_bytes must be >= 0")
    pinned = entry.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"artifact {name!r} pinned must be a bool")
    return {
        "name": name,
        "created_at": created.astimezone(timezone.utc),
        "size_bytes": size,
        "pinned": pinned,
    }


def _hour_key(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> tuple[int, ...]:
    year, week, _ = moment.isocalendar()
    return (year, week)


def _month_key(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month)
