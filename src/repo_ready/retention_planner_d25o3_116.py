"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune`` set.

Each artifact is a mapping with:

- ``name``: non-empty, unique string;
- ``created_at``: timezone-aware ``datetime`` or ISO 8601 string with an offset
  (``Z`` is accepted); it is compared in UTC;
- ``size_bytes``: non-negative integer;
- ``pinned``: optional boolean (default false).

The ``policy`` mapping sets non-negative integer counts:

- ``hourly``: keep the newest artifact of each of the N most recent UTC hours
  that contain artifacts;
- ``daily``, ``weekly`` (ISO week), ``monthly``: the same over UTC days, ISO
  weeks and calendar months;
- ``latest``: safety floor, the N newest artifacts are always kept.

Pinned artifacts are always kept.  Nothing is pruned except artifacts that
match no rule, so a zero count only removes that bucket rule, never the floor
or pins.  The result holds ``keep`` and ``prune`` (names, newest first),
``reclaimed_bytes`` (sum of pruned sizes), ``kept_bytes`` and ``reasons``
(name to sorted list of the rules that kept it).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

__all__ = ["DEFAULT_POLICY", "plan_retention"]

DEFAULT_POLICY: dict[str, int] = {"hourly": 24, "daily": 7, "weekly": 4, "monthly": 12, "latest": 3}
_COUNT_KEYS = tuple(DEFAULT_POLICY)


def plan_retention(artifacts: Iterable[Any], policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Classify artifacts into keep and prune sets under a GFS ``policy``.

    Missing policy keys use ``DEFAULT_POLICY``.  Raises ``TypeError`` for
    malformed artifacts or non-integer counts and ``ValueError`` for empty or
    duplicate names, naive or unparseable timestamps, negative sizes and
    negative counts.
    """
    rules = _policy(policy)
    items = _artifacts(artifacts)
    ordered = sorted(items, key=lambda item: (item["created_at"], item["name"]), reverse=True)

    reasons: dict[str, set[str]] = {item["name"]: set() for item in ordered}
    for item in ordered:
        if item["pinned"]:
            reasons[item["name"]].add("pinned")
    for item in ordered[: rules["latest"]]:
        reasons[item["name"]].add("latest")
    for period in ("hourly", "daily", "weekly", "monthly"):
        _mark_buckets(ordered, period, rules[period], reasons)

    keep = [item["name"] for item in ordered if reasons[item["name"]]]
    prune = [item["name"] for item in ordered if not reasons[item["name"]]]
    sizes = {item["name"]: item["size_bytes"] for item in ordered}
    return {
        "keep": keep,
        "prune": prune,
        "reclaimed_bytes": sum(sizes[name] for name in prune),
        "kept_bytes": sum(sizes[name] for name in keep),
        "reasons": {name: sorted(reasons[name]) for name in keep},
    }


def _mark_buckets(
    ordered: list[dict[str, Any]],
    period: str,
    count: int,
    reasons: dict[str, set[str]],
) -> None:
    """Keep the newest artifact in each of the ``count`` most recent ``period`` buckets."""
    if count == 0:
        return
    seen: set[tuple[int, ...]] = set()
    for item in ordered:  # newest first, so the first hit in a bucket is its newest
        key = _bucket_key(item["created_at"], period)
        if key in seen:
            continue
        if len(seen) == count:
            break
        seen.add(key)
        reasons[item["name"]].add(period)


def _bucket_key(moment: datetime, period: str) -> tuple[int, ...]:
    if period == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if period == "daily":
        return (moment.year, moment.month, moment.day)
    if period == "weekly":
        iso = moment.isocalendar()
        return (iso[0], iso[1])
    return (moment.year, moment.month)


def _policy(policy: Mapping[str, Any] | None) -> dict[str, int]:
    if policy is None:
        policy = {}
    if not isinstance(policy, Mapping):
        raise TypeError("policy must be a mapping of retention counts")
    rules = dict(DEFAULT_POLICY)
    for key in policy:
        if key not in DEFAULT_POLICY:
            raise ValueError(f"unknown policy key: {key!r}")
    for key in _COUNT_KEYS:
        if key not in policy:
            continue
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"policy {key!r} must be an integer")
        if value < 0:
            raise ValueError(f"policy {key!r} must be >= 0")
        rules[key] = value
    return rules


def _artifacts(artifacts: Iterable[Any]) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of artifact mappings")
    items: list[dict[str, Any]] = []
    names: set[str] = set()
    for raw in artifacts:
        if not isinstance(raw, Mapping):
            raise TypeError("each artifact must be a mapping")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if name in names:
            raise ValueError(f"duplicate artifact name: {name!r}")
        names.add(name)
        size = raw.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"artifact {name!r} size_bytes must be an integer")
        if size < 0:
            raise ValueError(f"artifact {name!r} size_bytes must be >= 0")
        pinned = raw.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"artifact {name!r} pinned must be a boolean")
        items.append(
            {
                "name": name,
                "created_at": _utc(raw.get("created_at"), name),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    return items


def _utc(value: Any, name: str) -> datetime:
    """Return ``value`` as an aware UTC datetime; reject naive or malformed timestamps."""
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"artifact {name!r} has an unparseable created_at") from exc
    if not isinstance(value, datetime):
        raise TypeError(f"artifact {name!r} created_at must be a datetime or ISO 8601 string")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"artifact {name!r} created_at must be timezone-aware")
    return value.astimezone(timezone.utc)
