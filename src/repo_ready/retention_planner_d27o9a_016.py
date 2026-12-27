"""Grandfather-father-son (GFS) retention planner for timestamped artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets.
Each artifact is a mapping with:

- ``name``: non-empty unique string;
- ``created_at``: timezone-aware ``datetime`` (converted to UTC internally);
- ``size_bytes``: non-negative integer;
- ``pinned``: optional bool (default false); pinned artifacts are never pruned.

Policy counts (all non-negative integers, default 0 except ``keep_latest``):

- ``hourly``: keep the newest artifact in each of the most recent N UTC hours
  that contain artifacts;
- ``daily``: same, bucketed by UTC calendar day;
- ``weekly``: same, bucketed by ISO week (UTC, Monday start);
- ``monthly``: same, bucketed by UTC calendar month;
- ``keep_latest``: safety floor; the newest N artifacts are always kept
  (default 1), even when every count is zero.

Pinned artifacts and the safety floor override the counts. The result holds
``keep`` and ``prune`` (names, newest first), ``reclaimed_bytes`` (total size
of pruned artifacts) and ``kept_bytes``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["RetentionPolicy", "plan_retention"]

_COUNT_FIELDS = ("hourly", "daily", "weekly", "monthly")


class RetentionPolicy(Mapping[str, int]):
    """Validated, immutable GFS counts plus the latest-N safety floor."""

    def __init__(
        self,
        hourly: int = 0,
        daily: int = 0,
        weekly: int = 0,
        monthly: int = 0,
        keep_latest: int = 1,
    ) -> None:
        values = {
            "hourly": hourly,
            "daily": daily,
            "weekly": weekly,
            "monthly": monthly,
            "keep_latest": keep_latest,
        }
        for field, value in values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer")
            if value < 0:
                raise ValueError(f"{field} must be >= 0, got {value}")
        self._values = values

    def __getitem__(self, key: str) -> int:
        return self._values[key]

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    @property
    def hourly(self) -> int:
        return self._values["hourly"]

    @property
    def daily(self) -> int:
        return self._values["daily"]

    @property
    def weekly(self) -> int:
        return self._values["weekly"]

    @property
    def monthly(self) -> int:
        return self._values["monthly"]

    @property
    def keep_latest(self) -> int:
        return self._values["keep_latest"]


def plan_retention(artifacts: Any, policy: RetentionPolicy | None = None) -> dict[str, Any]:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``TypeError`` for a non-sequence input or a non-mapping artifact and
    ``ValueError`` for missing or malformed fields, empty or duplicate names,
    naive datetimes and negative sizes.
    """
    if policy is None:
        policy = RetentionPolicy()
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    items = [_normalize(index, artifact) for index, artifact in enumerate(artifacts)]
    names = [item["name"] for item in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; ties broken by name so the output is deterministic.
    items.sort(key=lambda item: (-item["created"].timestamp(), item["name"]))

    keep: set[str] = set()
    for item in items:
        if item["pinned"]:
            keep.add(item["name"])
    for item in items[: policy.keep_latest]:
        keep.add(item["name"])

    buckets = {
        "hourly": lambda dt: (dt.year, dt.month, dt.day, dt.hour),
        "daily": lambda dt: (dt.year, dt.month, dt.day),
        "weekly": lambda dt: dt.isocalendar()[:2],
        "monthly": lambda dt: (dt.year, dt.month),
    }
    for field, key_of in buckets.items():
        _keep_newest_per_bucket(items, getattr(policy, field), key_of, keep)

    kept = [item for item in items if item["name"] in keep]
    pruned = [item for item in items if item["name"] not in keep]
    return {
        "keep": [item["name"] for item in kept],
        "prune": [item["name"] for item in pruned],
        "kept_bytes": sum(item["size_bytes"] for item in kept),
        "reclaimed_bytes": sum(item["size_bytes"] for item in pruned),
    }


def _keep_newest_per_bucket(items, limit, key_of, keep: set[str]) -> None:  # type: ignore[no-untyped-def]
    """Add the newest artifact of each of the ``limit`` newest buckets to ``keep``."""
    if limit == 0:
        return
    chosen: dict[Any, str] = {}
    for item in items:  # newest first, so the first hit per bucket is the newest
        key = key_of(item["created"])
        if key not in chosen:
            chosen[key] = item["name"]
    # Buckets are visited newest first because dict keeps insertion order.
    for name in list(chosen.values())[:limit]:
        keep.add(name)


def _normalize(index: int, artifact: Any) -> dict[str, Any]:
    """Validate one artifact mapping and return its normalized fields."""
    if not isinstance(artifact, Mapping):
        raise TypeError(f"artifact at index {index} must be a mapping")
    name = artifact.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"artifact at index {index} needs a non-empty string name")
    created = artifact.get("created_at")
    if not isinstance(created, datetime):
        raise ValueError(f"artifact {name!r} needs a datetime created_at")
    if created.tzinfo is None or created.utcoffset() is None:
        raise ValueError(f"artifact {name!r} created_at must be timezone-aware")
    size = artifact.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError(f"artifact {name!r} size_bytes must be an integer")
    if size < 0:
        raise ValueError(f"artifact {name!r} size_bytes must be >= 0")
    pinned = artifact.get("pinned", False)
    if not isinstance(pinned, bool):
        raise ValueError(f"artifact {name!r} pinned must be a bool")
    return {
        "name": name,
        "created": created.astimezone(timezone.utc),
        "size_bytes": size,
        "pinned": pinned,
    }
