"""Plan which timestamped build artifacts to keep under GFS-style retention.

``plan_retention`` takes a sequence of artifact mappings shaped like::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware ``datetime``; it is converted to UTC before bucketing.

Retention is expressed with four grandfather-father-son counts:

- ``hourly``: keep the newest artifact in each of the most recent N UTC hours;
- ``daily``: keep the newest artifact in each of the most recent N UTC days;
- ``weekly``: keep the newest artifact in each of the most recent N ISO weeks;
- ``monthly``: keep the newest artifact in each of the most recent N UTC months.

On top of those, every pinned artifact is kept, and the ``latest`` newest
artifacts are kept as a safety floor even when every count is zero.  Anything
else is marked for pruning.  Pinned artifacts are never marked for pruning.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``reclaimed_bytes`` (sum of the sizes of the pruned artifacts) and ``reasons``
(for each kept name, the sorted list of rules that kept it).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["RETENTION_KINDS", "plan_retention"]

RETENTION_KINDS = ("hourly", "daily", "weekly", "monthly")
_REASON_ORDER = ("pinned", "latest", *RETENTION_KINDS)


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 0,
) -> dict[str, Any]:
    """Split ``artifacts`` into keep and prune sets.

    Raises ``TypeError`` when ``artifacts`` is not a sequence of mappings or an
    artifact field has the wrong type, and ``ValueError`` for empty or
    duplicate names, naive or non-datetime timestamps, negative sizes and
    negative or non-integer retention counts.
    """
    counts = {kind: _count(value, kind) for kind, value in zip(RETENTION_KINDS, (hourly, daily, weekly, monthly))}
    floor = _count(latest, "latest")
    newest = sorted(_normalize(artifacts), key=lambda item: (item["created"], item["name"]), reverse=True)

    reasons: dict[str, set[str]] = {item["name"]: set() for item in newest}
    for index, item in enumerate(newest):
        if item["pinned"]:
            reasons[item["name"]].add("pinned")
        if index < floor:
            reasons[item["name"]].add("latest")

    for kind in RETENTION_KINDS:
        limit = counts[kind]
        if limit == 0:
            continue
        seen: set[Any] = set()
        for item in newest:
            bucket = _bucket(kind, item["created"])
            if bucket in seen:
                continue
            if len(seen) == limit:
                break
            seen.add(bucket)
            reasons[item["name"]].add(kind)

    keep = [item["name"] for item in newest if reasons[item["name"]]]
    prune = [item for item in newest if not reasons[item["name"]]]
    return {
        "keep": keep,
        "prune": [item["name"] for item in prune],
        "reclaimed_bytes": sum(item["size_bytes"] for item in prune),
        "reasons": {
            name: [reason for reason in _REASON_ORDER if reason in reasons[name]] for name in keep
        },
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _count(value: Any, label: str) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _normalize(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    items: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, Mapping):
            raise TypeError(f"artifact {index} must be a mapping")
        name = artifact.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"artifact {index} needs a non-empty string name")
        if name in names:
            raise ValueError(f"duplicate artifact name: {name!r}")
        names.add(name)

        created = artifact.get("created_at")
        if not isinstance(created, datetime):
            raise TypeError(f"artifact {name!r} created_at must be a datetime")
        if created.utcoffset() is None:
            raise ValueError(f"artifact {name!r} created_at must be timezone-aware")

        size = artifact.get("size_bytes")
        if not _is_int(size) or size < 0:
            raise ValueError(f"artifact {name!r} size_bytes must be a non-negative integer")

        pinned = artifact.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"artifact {name!r} pinned must be a bool")

        items.append(
            {
                "name": name,
                "created": created.astimezone(timezone.utc),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    return items


def _bucket(kind: str, created: datetime) -> Any:
    """Return the UTC calendar bucket that ``created`` falls into for ``kind``."""
    if kind == "hourly":
        return (created.year, created.month, created.day, created.hour)
    if kind == "daily":
        return (created.year, created.month, created.day)
    if kind == "weekly":
        iso = created.isocalendar()
        return (iso[0], iso[1])
    return (created.year, created.month)
