"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` accepts a sequence of artifact mappings::

    {"name": "build-2024-01-01T00-10", "created": "2024-01-01T00:10:00Z",
     "size_bytes": 1024, "pinned": False}

- ``name``: non-empty, unique string;
- ``created``: a timezone-aware ``datetime`` or an ISO 8601 string with an
  offset (``Z`` is accepted).  Values are converted to UTC before bucketing;
- ``size_bytes``: non-negative integer;
- ``pinned``: optional boolean, ``False`` when absent.  Pinned artifacts are
  always kept.

Grandfather-father-son style buckets are counted in UTC, newest first.  For
each of ``hourly``, ``daily``, ``weekly`` and ``monthly`` the newest artifact
of each of the most recent N distinct buckets is kept (weeks are ISO weeks).
The ``latest`` safety floor keeps the N newest artifacts regardless of the
bucket counts.  Pinned artifacts are never pruned.  Everything else is pruned.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``reclaimed_bytes`` (total size of pruned artifacts) and ``kept_bytes``.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["plan_retention"]

_UTC = _dt.timezone.utc


@dataclass(frozen=True)
class _Record:
    name: str
    created: _dt.datetime
    size: int
    pinned: bool


def plan_retention(
    artifacts: Any,
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` sets.

    Raises ``TypeError`` for wrongly typed input and ``ValueError`` for empty
    or malformed values (negative counts, naive timestamps, duplicate names).
    """
    for label, value in (
        ("hourly", hourly),
        ("daily", daily),
        ("weekly", weekly),
        ("monthly", monthly),
        ("latest", latest),
    ):
        _count(label, value)

    records = [_record(item) for item in _items(artifacts)]
    names = [record.name for record in records]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(records, key=lambda record: (record.created, record.name), reverse=True)
    keep: set[str] = {record.name for record in ordered[:latest]}
    keep.update(record.name for record in ordered if record.pinned)
    keep.update(_newest_per_bucket(ordered, hourly, _hour_key))
    keep.update(_newest_per_bucket(ordered, daily, _day_key))
    keep.update(_newest_per_bucket(ordered, weekly, _week_key))
    keep.update(_newest_per_bucket(ordered, monthly, _month_key))

    kept = [record for record in ordered if record.name in keep]
    pruned = [record for record in ordered if record.name not in keep]
    return {
        "keep": [record.name for record in kept],
        "prune": [record.name for record in pruned],
        "reclaimed_bytes": sum(record.size for record in pruned),
        "kept_bytes": sum(record.size for record in kept),
    }


def _count(label: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be >= 0")


def _items(artifacts: Any) -> Sequence[Any]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of mappings")
    return artifacts


def _record(item: Any) -> _Record:
    if not isinstance(item, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    size = item.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"size_bytes of {name!r} must be an integer")
    if size < 0:
        raise ValueError(f"size_bytes of {name!r} must be >= 0")
    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"pinned of {name!r} must be a boolean")
    return _Record(name, _timestamp(name, item.get("created")), size, pinned)


def _timestamp(name: str, value: Any) -> _dt.datetime:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = _dt.datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid created timestamp for {name!r}: {value!r}") from exc
    if not isinstance(value, _dt.datetime):
        raise TypeError(f"created of {name!r} must be a datetime or ISO 8601 string")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"created of {name!r} must be timezone-aware")
    return value.astimezone(_UTC)


def _hour_key(moment: _dt.datetime) -> tuple[int, int, int, int]:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: _dt.datetime) -> tuple[int, int, int]:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: _dt.datetime) -> tuple[int, int]:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: _dt.datetime) -> tuple[int, int]:
    return (moment.year, moment.month)


def _newest_per_bucket(
    ordered: Sequence[_Record],
    count: int,
    key: Callable[[_dt.datetime], Any],
) -> set[str]:
    """Return the newest artifact of each of the ``count`` most recent buckets.

    ``ordered`` must be sorted newest first, so the first artifact seen for a
    bucket is its newest one and dictionary order lists buckets newest first.
    """
    if count == 0:
        return set()
    newest: dict[Any, str] = {}
    for record in ordered:
        newest.setdefault(key(record.created), record.name)
    return set(list(newest.values())[:count])
