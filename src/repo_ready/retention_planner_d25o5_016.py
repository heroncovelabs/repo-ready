"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets.  Each
artifact is a mapping shaped like::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  ``created_at`` must be a
timezone-aware datetime; it is converted to UTC before any bucketing.

Retention works like grandfather-father-son rotation.  For each of the
``hourly``, ``daily``, ``weekly`` and ``monthly`` counts, the newest artifact
of each of the most recent N calendar buckets (UTC hour, UTC day, ISO week,
UTC month) is kept.  Two protections always apply and are never pruned:

- every artifact with ``pinned`` set to true;
- the ``latest`` newest artifacts (a safety floor, default 1), even when all
  retention counts are zero.

Results are sorted newest first (ties broken by name).  ``reclaimed_bytes`` is
the total size of the pruned artifacts; ``kept_bytes`` is the total size of the
kept ones.  ``reasons`` maps every kept name to the sorted list of rules that
kept it (``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly``, ``monthly``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["BUCKET_KINDS", "plan_retention"]

BUCKET_KINDS = ("hourly", "daily", "weekly", "monthly")


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> dict[str, Any]:
    """Classify ``artifacts`` into keep and prune sets.

    Returns a dict with ``keep`` and ``prune`` (lists of artifact names, newest
    first), ``reclaimed_bytes``, ``kept_bytes`` and ``reasons``.

    Raises ``TypeError`` for a non-sequence input, a non-mapping artifact or a
    non-integer count/size, and ``ValueError`` for empty or duplicate names,
    naive or non-datetime timestamps, negative sizes or negative counts.
    """
    counts = {
        "hourly": _count(hourly, "hourly"),
        "daily": _count(daily, "daily"),
        "weekly": _count(weekly, "weekly"),
        "monthly": _count(monthly, "monthly"),
    }
    floor = _count(latest, "latest")
    entries = _entries(artifacts)

    # Newest first; name breaks ties so the output is deterministic.
    entries.sort(key=lambda entry: (-entry["created_at"].timestamp(), entry["name"]))

    reasons: dict[str, set[str]] = {entry["name"]: set() for entry in entries}
    for entry in entries[:floor]:
        reasons[entry["name"]].add("latest")
    for entry in entries:
        if entry["pinned"]:
            reasons[entry["name"]].add("pinned")
    for kind in BUCKET_KINDS:
        for name in _bucket_winners(entries, kind, counts[kind]):
            reasons[name].add(kind)

    keep = [entry for entry in entries if reasons[entry["name"]]]
    prune = [entry for entry in entries if not reasons[entry["name"]]]
    return {
        "keep": [entry["name"] for entry in keep],
        "prune": [entry["name"] for entry in prune],
        "reclaimed_bytes": sum(entry["size_bytes"] for entry in prune),
        "kept_bytes": sum(entry["size_bytes"] for entry in keep),
        "reasons": {entry["name"]: sorted(reasons[entry["name"]]) for entry in keep},
    }


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def _entries(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(artifacts):
        if not isinstance(item, Mapping):
            raise TypeError(f"artifact {index} must be a mapping")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"artifact {index} needs a non-empty name")
        name = name.strip()
        if name in seen:
            raise ValueError(f"duplicate artifact name: {name}")
        seen.add(name)
        created = item.get("created_at")
        if not isinstance(created, datetime):
            raise TypeError(f"artifact {name!r} created_at must be a datetime")
        if created.utcoffset() is None:
            raise ValueError(f"artifact {name!r} created_at must be timezone-aware")
        size = item.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"artifact {name!r} size_bytes must be an integer")
        if size < 0:
            raise ValueError(f"artifact {name!r} size_bytes must be non-negative")
        pinned = item.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"artifact {name!r} pinned must be a boolean")
        entries.append(
            {
                "name": name,
                "created_at": created.astimezone(timezone.utc),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    return entries


def _bucket_key(kind: str, when: datetime) -> tuple[int, ...]:
    if kind == "hourly":
        return (when.year, when.month, when.day, when.hour)
    if kind == "daily":
        return (when.year, when.month, when.day)
    if kind == "weekly":
        iso_year, iso_week, _ = when.isocalendar()
        return (iso_year, iso_week)
    return (when.year, when.month)


def _bucket_winners(entries: list[dict[str, Any]], kind: str, limit: int) -> list[str]:
    """Return the newest artifact of each of the ``limit`` most recent buckets.

    ``entries`` must already be sorted newest first, so the first ``limit``
    distinct bucket keys encountered are the most recent buckets.
    """
    winners: list[str] = []
    keys: list[tuple[int, ...]] = []
    for entry in entries:
        if limit == 0:
            break
        key = _bucket_key(kind, entry["created_at"])
        if key in keys:
            continue
        if len(keys) == limit:
            break
        keys.append(key)
        winners.append(entry["name"])
    return winners
