"""Plan which timestamped build artifacts to keep under a GFS retention policy.

``plan_retention`` takes artifacts shaped like::

    {"name": "app-1.2.3.tar.gz", "created_at": "2024-03-10T10:50:00+00:00",
     "size_bytes": 1024, "pinned": False}

``created_at`` must be a timezone-aware ``datetime`` or an ISO-8601 string with
an explicit offset (``Z`` is accepted).  Timestamps are converted to UTC before
bucketing.  ``pinned`` is optional and defaults to ``False``.

A :class:`RetentionPolicy` sets how many hourly, daily, weekly and monthly
buckets to keep (UTC calendar hours, days, ISO weeks and months).  For each
granularity the newest artifact of each of the newest N buckets is kept.  The
``latest`` safety floor keeps the N newest artifacts regardless of buckets.
Pinned artifacts are always kept.

The result holds ``keep`` and ``prune`` (artifact names, newest first),
``reclaimed_bytes`` (total size of pruned artifacts), ``kept_bytes``, and
``reasons`` (for each kept name, the sorted list of reasons it is kept:
``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly`` or ``monthly``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["RetentionPolicy", "plan_retention"]

GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor.

    All fields are non-negative integers; ``0`` disables that granularity.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest: int = 1

    def __post_init__(self) -> None:
        for field in (*GRANULARITIES, "latest"):
            _validate_count(getattr(self, field), field)


def plan_retention(
    artifacts: Iterable[Mapping[str, Any]], policy: RetentionPolicy | None = None
) -> dict[str, Any]:
    """Classify artifacts into ``keep`` and ``prune`` under ``policy``.

    Raises ``TypeError`` for non-mapping artifacts or wrongly typed fields and
    ``ValueError`` for missing or empty names, duplicate names, naive or
    malformed timestamps, negative sizes and invalid policy counts.
    """
    if policy is None:
        policy = RetentionPolicy()
    records = _records(artifacts)  # newest first

    reasons: dict[str, list[str]] = {record["name"]: [] for record in records}
    for index, record in enumerate(records):
        if record["pinned"]:
            reasons[record["name"]].append("pinned")
        if index < policy.latest:
            reasons[record["name"]].append("latest")

    for granularity in GRANULARITIES:
        limit = getattr(policy, granularity)
        buckets: set[tuple[int, ...]] = set()
        for record in records:
            if limit == 0:
                break
            key = _bucket(granularity, record["created"])
            if key in buckets:
                continue
            if len(buckets) == limit:
                break
            buckets.add(key)
            reasons[record["name"]].append(granularity)

    keep: list[str] = []
    prune: list[str] = []
    kept_bytes = 0
    reclaimed_bytes = 0
    for record in records:
        name = record["name"]
        if reasons[name]:
            keep.append(name)
            kept_bytes += record["size_bytes"]
        else:
            prune.append(name)
            reclaimed_bytes += record["size_bytes"]

    protected_pruned = [r["name"] for r in records if r["pinned"] and r["name"] in prune]
    if protected_pruned:  # pragma: no cover - guarded by construction above
        raise RuntimeError(f"protected artifacts marked for deletion: {protected_pruned}")

    return {
        "keep": keep,
        "prune": prune,
        "reclaimed_bytes": reclaimed_bytes,
        "kept_bytes": kept_bytes,
        "reasons": {name: sorted(reasons[name]) for name in keep},
    }


def _validate_count(value: Any, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")


def _records(artifacts: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of mappings")
    records = []
    seen: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, Mapping):
            raise TypeError("each artifact must be a mapping")
        name = artifact.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if name in seen:
            raise ValueError(f"duplicate artifact name: {name!r}")
        seen.add(name)
        size = artifact.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"artifact {name!r}: size_bytes must be an integer")
        if size < 0:
            raise ValueError(f"artifact {name!r}: size_bytes must be non-negative")
        pinned = artifact.get("pinned", False)
        if not isinstance(pinned, bool):
            raise TypeError(f"artifact {name!r}: pinned must be a boolean")
        records.append(
            {
                "name": name,
                "created": _timestamp(name, artifact.get("created_at")),
                "size_bytes": size,
                "pinned": pinned,
            }
        )
    records.sort(key=lambda record: (record["created"], record["name"]), reverse=True)
    return records


def _timestamp(name: str, value: Any) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"artifact {name!r}: created_at is not ISO-8601") from exc
    if not isinstance(value, datetime):
        raise TypeError(f"artifact {name!r}: created_at must be a datetime or ISO-8601 string")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"artifact {name!r}: created_at must be timezone-aware")
    return value.astimezone(timezone.utc)


def _bucket(granularity: str, created: datetime) -> tuple[int, ...]:
    if granularity == "hourly":
        return (created.year, created.month, created.day, created.hour)
    if granularity == "daily":
        return (created.year, created.month, created.day)
    if granularity == "weekly":
        year, week, _ = created.isocalendar()
        return (year, week)
    return (created.year, created.month)
