"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "created_at": datetime(...), "size_bytes": 1024, "pinned": False}

``created_at`` must be timezone-aware; it is compared in UTC.  ``pinned`` is
optional and defaults to ``False``.

Keep rules (grandfather-father-son style), applied to the artifacts newest first:

- ``latest``: the newest ``min_latest`` artifacts are always kept (safety floor);
- ``pinned``: every pinned artifact is always kept;
- ``hourly`` / ``daily`` / ``weekly`` / ``monthly``: the newest artifact in each of
  the ``N`` most recent distinct UTC hour, UTC day, ISO week or UTC calendar month
  is kept, where ``N`` is the matching count (``0`` disables that rule).

Everything else is marked for pruning.  The result holds ``keep`` and ``prune``
name lists (newest first), ``reasons`` for every kept name, ``kept_bytes`` and
``reclaimed_bytes`` (the total size of the pruned artifacts).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]

_BUCKET_KEYS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 3,
) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets.

    Raises ``TypeError`` for a non-sequence ``artifacts``, non-mapping entries or
    wrongly typed fields, and ``ValueError`` for missing or empty names, naive
    timestamps, negative sizes or counts, and duplicate names.
    """
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("min_latest", min_latest)
    records = _records(artifacts)
    records.sort(key=lambda record: (record["created_at"], record["name"]), reverse=True)

    reasons: list[set[str]] = [set() for _ in records]
    for index in range(min(floor, len(records))):
        reasons[index].add("latest")
    for index, record in enumerate(records):
        if record["pinned"]:
            reasons[index].add("pinned")
    for label, key_of in _BUCKET_KEYS.items():
        for index in _gfs_select(records, key_of, counts[label]):
            reasons[index].add(label)

    keep: list[str] = []
    prune: list[str] = []
    kept_reasons: dict[str, list[str]] = {}
    kept_bytes = 0
    reclaimed_bytes = 0
    for index, record in enumerate(records):
        if reasons[index]:
            keep.append(record["name"])
            kept_reasons[record["name"]] = sorted(reasons[index])
            kept_bytes += record["size_bytes"]
        else:
            prune.append(record["name"])
            reclaimed_bytes += record["size_bytes"]
    return {
        "keep": keep,
        "prune": prune,
        "reasons": kept_reasons,
        "kept_bytes": kept_bytes,
        "reclaimed_bytes": reclaimed_bytes,
    }


def _count(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value}")
    return value


def _records(artifacts: Any) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in artifacts:
        if not isinstance(item, Mapping):
            raise TypeError("each artifact must be a mapping")
        name = _name(item)
        if name in seen:
            raise ValueError(f"duplicate artifact name: {name!r}")
        seen.add(name)
        records.append(
            {
                "name": name,
                "created_at": _timestamp(name, item),
                "size_bytes": _size(name, item),
                "pinned": _pinned(name, item),
            }
        )
    return records


def _name(item: Mapping[str, Any]) -> str:
    if "name" not in item:
        raise ValueError("artifact is missing 'name'")
    name = item["name"]
    if not isinstance(name, str):
        raise TypeError("artifact name must be a string")
    if not name.strip():
        raise ValueError("artifact name must not be empty")
    return name.strip()


def _timestamp(name: str, item: Mapping[str, Any]) -> datetime:
    if "created_at" not in item:
        raise ValueError(f"artifact {name!r} is missing 'created_at'")
    value = item["created_at"]
    if not isinstance(value, datetime):
        raise TypeError(f"artifact {name!r} created_at must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"artifact {name!r} created_at must be timezone-aware")
    return value.astimezone(timezone.utc)


def _size(name: str, item: Mapping[str, Any]) -> int:
    if "size_bytes" not in item:
        raise ValueError(f"artifact {name!r} is missing 'size_bytes'")
    value = item["size_bytes"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"artifact {name!r} size_bytes must be an int")
    if value < 0:
        raise ValueError(f"artifact {name!r} size_bytes must be >= 0")
    return value


def _pinned(name: str, item: Mapping[str, Any]) -> bool:
    value = item.get("pinned", False)
    if not isinstance(value, bool):
        raise TypeError(f"artifact {name!r} pinned must be a bool")
    return value


def _gfs_select(
    records: list[dict[str, Any]],
    key_of: Callable[[datetime], tuple[int, ...]],
    count: int,
) -> set[int]:
    """Return indexes of the newest artifact in each of the ``count`` newest buckets.

    ``records`` must be sorted newest first.
    """
    if count == 0:
        return set()
    buckets: set[tuple[int, ...]] = set()
    chosen: set[int] = set()
    for index, record in enumerate(records):
        key = key_of(record["created_at"])
        if key in buckets:
            continue
        if len(buckets) == count:
            break
        buckets.add(key)
        chosen.add(index)
    return chosen
