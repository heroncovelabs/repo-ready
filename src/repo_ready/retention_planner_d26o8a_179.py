"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "created_at": datetime(..., tzinfo=timezone.utc),
     "size_bytes": 1024, "pinned": False}

``pinned`` is optional and defaults to ``False``.  Timestamps must be
timezone-aware; they are compared and bucketed in UTC.

Retention tiers (``hourly``, ``daily``, ``weekly``, ``monthly``) each keep the
newest artifact of the N most recent distinct UTC buckets (hour, day, ISO week,
calendar month).  Independently of the tiers, every pinned artifact is kept and
the ``min_latest`` newest artifacts form a safety floor that is always kept,
even when every retention count is zero.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``reclaimed_bytes`` (total size of pruned artifacts), ``kept_bytes`` and
``reasons`` (for each kept name, the list of reasons: ``pinned``, ``latest``
and/or tier names).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["TIERS", "plan_retention"]

TIERS = ("hourly", "daily", "weekly", "monthly")
_PINNED = "pinned"
_LATEST = "latest"


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under a GFS policy.

    Raises ``TypeError`` or ``ValueError`` for malformed artifacts, duplicate
    or empty names, naive timestamps, negative sizes or counts, and non-integer
    counts.
    """
    counts = {"hourly": hourly, "daily": daily, "weekly": weekly, "monthly": monthly}
    for label, value in counts.items():
        _non_negative_int(value, label)
    _non_negative_int(min_latest, "min_latest")
    records = _records(artifacts)

    reasons: dict[str, list[str]] = {record["name"]: [] for record in records}
    for index, record in enumerate(records):
        if record["pinned"]:
            reasons[record["name"]].append(_PINNED)
        if index < min_latest:
            reasons[record["name"]].append(_LATEST)
    for tier in TIERS:
        seen: set[Any] = set()
        for record in records:
            if len(seen) >= counts[tier]:
                break
            bucket = _bucket(tier, record["created_at"])
            if bucket in seen:
                continue
            seen.add(bucket)
            reasons[record["name"]].append(tier)

    keep = [record for record in records if reasons[record["name"]]]
    prune = [record for record in records if not reasons[record["name"]]]
    return {
        "keep": [record["name"] for record in keep],
        "prune": [record["name"] for record in prune],
        "reclaimed_bytes": sum(record["size_bytes"] for record in prune),
        "kept_bytes": sum(record["size_bytes"] for record in keep),
        "reasons": {record["name"]: reasons[record["name"]] for record in keep},
    }


def _non_negative_int(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must not be negative")


def _records(artifacts: Any) -> list[dict[str, Any]]:
    """Validate artifacts and return them normalized, newest first."""
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    records = []
    names: set[str] = set()
    for artifact in artifacts:
        record = _record(artifact)
        if record["name"] in names:
            raise ValueError(f"duplicate artifact name: {record['name']!r}")
        names.add(record["name"])
        records.append(record)
    # Stable sorts: name ascending as the tie-breaker for equal timestamps.
    records.sort(key=lambda record: record["name"])
    records.sort(key=lambda record: record["created_at"], reverse=True)
    return records


def _record(artifact: Any) -> dict[str, Any]:
    if not isinstance(artifact, Mapping):
        raise TypeError("each artifact must be a mapping")
    for key in ("name", "created_at", "size_bytes"):
        if key not in artifact:
            raise ValueError(f"artifact is missing {key!r}")
    name = artifact["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    created_at = artifact["created_at"]
    if not isinstance(created_at, datetime):
        raise TypeError(f"{name}: created_at must be a datetime")
    if created_at.utcoffset() is None:
        raise ValueError(f"{name}: created_at must be timezone-aware")
    size_bytes = artifact["size_bytes"]
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int):
        raise TypeError(f"{name}: size_bytes must be an integer")
    if size_bytes < 0:
        raise ValueError(f"{name}: size_bytes must not be negative")
    pinned = artifact.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"{name}: pinned must be a boolean")
    return {
        "name": name,
        "created_at": created_at.astimezone(timezone.utc),
        "size_bytes": size_bytes,
        "pinned": pinned,
    }


def _bucket(tier: str, when: datetime) -> Any:
    """Return the UTC bucket key of ``when`` for a retention tier."""
    if tier == "hourly":
        return when.replace(minute=0, second=0, microsecond=0)
    if tier == "daily":
        return when.date()
    if tier == "weekly":
        iso = when.isocalendar()
        return (iso[0], iso[1])
    return (when.year, when.month)
