"""Plan which timestamped build artifacts to keep or prune using GFS retention.

``plan_retention`` takes a sequence of artifacts, each a mapping with:

- ``name``: non-empty string identifying the artifact;
- ``timestamp``: timezone-aware :class:`datetime.datetime` (converted to UTC);
- ``size_bytes``: non-negative integer size of the artifact;
- ``pinned``: optional boolean; pinned artifacts are never pruned.

and a policy with non-negative integer counts ``hourly``, ``daily``,
``weekly``, ``monthly`` plus ``min_latest`` (a safety floor of the newest
artifacts that are always kept, even when every count is zero).

GFS semantics: for each of the most recent ``N`` hour/day/week/month buckets
(UTC; weeks start on Monday) that contains at least one artifact, the newest
artifact in that bucket is kept.  Buckets are counted from the newest artifact
backwards, so the policy is deterministic for a given input set.

The result holds ``keep`` and ``prune`` (lists of artifact names, newest
first), ``reclaimed_bytes`` (sum of sizes of pruned artifacts) and
``reasons`` (name -> sorted list of reasons it was kept).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = ["RetentionPolicy", "plan_retention"]

_BUCKETS = ("hourly", "daily", "weekly", "monthly")


class RetentionPolicy:
    """Validated retention counts for the GFS planner."""

    __slots__ = ("hourly", "daily", "weekly", "monthly", "min_latest")

    def __init__(
        self,
        hourly: int = 0,
        daily: int = 0,
        weekly: int = 0,
        monthly: int = 0,
        min_latest: int = 0,
    ) -> None:
        values = {
            "hourly": hourly,
            "daily": daily,
            "weekly": weekly,
            "monthly": monthly,
            "min_latest": min_latest,
        }
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{key} must be an integer")
            if value < 0:
                raise ValueError(f"{key} must be non-negative")
        self.hourly = hourly
        self.daily = daily
        self.weekly = weekly
        self.monthly = monthly
        self.min_latest = min_latest


def plan_retention(artifacts: Any, policy: RetentionPolicy | None = None) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under ``policy``.

    Raises ``TypeError`` / ``ValueError`` for malformed artifacts (non-mapping,
    missing or empty name, naive or non-datetime timestamp, negative or
    non-integer size, non-boolean ``pinned``) and for duplicate names.
    """
    if policy is None:
        policy = RetentionPolicy()
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")

    items = [_parse(entry, index) for index, entry in enumerate(artifacts)]
    names = [item["name"] for item in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties deterministically.
    items.sort(key=lambda item: (-item["ts"].timestamp(), item["name"]))

    reasons: dict[str, set[str]] = {item["name"]: set() for item in items}

    for item in items[: policy.min_latest]:
        reasons[item["name"]].add("latest")
    for item in items:
        if item["pinned"]:
            reasons[item["name"]].add("pinned")

    for bucket in _BUCKETS:
        limit = getattr(policy, bucket)
        if limit == 0:
            continue
        seen: list[Any] = []
        for item in items:
            key = _bucket_key(item["ts"], bucket)
            if key in seen:
                continue
            seen.append(key)
            if len(seen) > limit:
                break
            reasons[item["name"]].add(bucket)

    keep: list[str] = []
    prune: list[str] = []
    reclaimed = 0
    for item in items:
        name = item["name"]
        if reasons[name]:
            keep.append(name)
        else:
            prune.append(name)
            reclaimed += item["size"]

    return {
        "keep": keep,
        "prune": prune,
        "reclaimed_bytes": reclaimed,
        "reasons": {name: sorted(reasons[name]) for name in keep},
    }


def _parse(entry: Any, index: int) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise TypeError(f"artifact #{index} must be a mapping")
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"artifact #{index} needs a non-empty name")
    name = name.strip()

    ts = entry.get("timestamp")
    if not isinstance(ts, datetime):
        raise TypeError(f"artifact {name!r} timestamp must be a datetime")
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {name!r} timestamp must be timezone-aware")
    ts = ts.astimezone(timezone.utc)

    size = entry.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"artifact {name!r} size_bytes must be an integer")
    if size < 0:
        raise ValueError(f"artifact {name!r} size_bytes must be non-negative")

    pinned = entry.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"artifact {name!r} pinned must be a boolean")

    return {"name": name, "ts": ts, "size": size, "pinned": pinned}


def _bucket_key(ts: datetime, bucket: str) -> Any:
    if bucket == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if bucket == "daily":
        return (ts.year, ts.month, ts.day)
    if bucket == "weekly":
        monday = ts.date() - timedelta(days=ts.weekday())
        return (monday.year, monday.month, monday.day)
    return (ts.year, ts.month)
