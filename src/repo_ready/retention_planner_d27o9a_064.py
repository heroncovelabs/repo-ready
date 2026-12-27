"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes a sequence of artifact mappings::

    {"name": "build-42", "created_at": "2024-03-10T10:00:00+00:00",
     "size_bytes": 1024, "pinned": False}

``created_at`` is a timezone-aware ``datetime`` or an ISO 8601 string with an
offset (``Z`` is accepted); it is converted to UTC before bucketing.  ``pinned``
is optional and defaults to ``False``.

Artifacts are ordered newest first (ties broken by name, descending).  For each
granularity (hourly, daily, weekly ISO, monthly; all UTC) the newest artifact of
each of the most recent ``N`` distinct buckets is kept.  The newest ``latest``
artifacts are always kept as a safety floor, and pinned artifacts are always
kept, even when every retention count is zero.  Everything else is pruned.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``protected`` (kept names that are pinned or within the latest-N floor),
``reclaimed_bytes`` (sum of pruned sizes) and ``total`` artifacts.  Malformed
input raises ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["plan_retention"]


@dataclass(frozen=True)
class _Artifact:
    name: str
    created: datetime
    size: int
    pinned: bool


_BUCKETS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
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
    latest: int = 1,
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` sets.

    ``hourly``, ``daily``, ``weekly`` and ``monthly`` are the number of most
    recent UTC buckets to keep one artifact for; ``latest`` is the minimum
    number of newest artifacts to keep regardless of the other counts.
    Pinned artifacts are never pruned.

    Raises ``TypeError`` when ``artifacts`` is not a sequence or an entry is
    not a mapping of the wrong type, and ``ValueError`` for empty or
    out-of-range names, naive or unparsable timestamps, negative sizes or
    counts, and duplicate names.
    """
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Sequence):
        raise TypeError("artifacts must be a sequence of artifact mappings")
    limits = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("latest", latest)

    records = [_record(item) for item in artifacts]
    seen_names: set[str] = set()
    for record in records:
        if record.name in seen_names:
            raise ValueError(f"duplicate artifact name: {record.name!r}")
        seen_names.add(record.name)

    ordered = sorted(records, key=lambda r: (r.created, r.name), reverse=True)
    protected = {r.name for r in ordered[:floor] if floor} | {r.name for r in ordered if r.pinned}
    keep = set(protected)
    for period, limit in limits.items():
        keep |= _bucket_keepers(ordered, _BUCKETS[period], limit)

    pruned = [r for r in ordered if r.name not in keep]
    return {
        "keep": [r.name for r in ordered if r.name in keep],
        "prune": [r.name for r in pruned],
        "protected": [r.name for r in ordered if r.name in protected],
        "reclaimed_bytes": sum(r.size for r in pruned),
        "total": len(ordered),
    }


def _bucket_keepers(
    ordered: Sequence[_Artifact],
    bucket_of: Callable[[datetime], tuple[int, ...]],
    limit: int,
) -> set[str]:
    """Return the newest artifact of each of the ``limit`` most recent buckets."""
    keepers: set[str] = set()
    buckets: set[tuple[int, ...]] = set()
    for record in ordered:
        key = bucket_of(record.created)
        if key in buckets:
            continue
        if len(buckets) >= limit:
            break
        buckets.add(key)
        keepers.add(record.name)
    return keepers


def _record(item: Any) -> _Artifact:
    if not isinstance(item, Mapping):
        raise TypeError("each artifact must be a mapping")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("artifact name must be a non-empty string")
    name = name.strip()
    created = _utc(name, item.get("created_at"))
    size = item.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"{name}: size_bytes must be an integer")
    if size < 0:
        raise ValueError(f"{name}: size_bytes must be non-negative")
    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        raise TypeError(f"{name}: pinned must be a boolean")
    return _Artifact(name=name, created=created, size=size, pinned=pinned)


def _utc(name: str, value: Any) -> datetime:
    """Return ``value`` as an aware UTC datetime, rejecting naive timestamps."""
    parsed = value
    if isinstance(value, str):
        text = value.strip()
        if text[-1:] in ("Z", "z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{name}: invalid created_at timestamp {value!r}") from exc
    if not isinstance(parsed, datetime):
        raise TypeError(f"{name}: created_at must be a datetime or ISO 8601 string")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name}: created_at must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _count(label: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value
