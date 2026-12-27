"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son (GFS) rules:

- ``hourly``: the newest artifact in each of the most recent N UTC hours;
- ``daily``: the newest artifact in each of the most recent N UTC days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks;
- ``monthly``: the newest artifact in each of the most recent N UTC months.

Independently of those counts, the ``latest`` newest artifacts are always kept
(a safety floor) and every artifact marked ``pinned`` is always kept, even when
all retention counts are zero.  Nothing protected is ever marked for deletion.

Each artifact is a mapping with ``name`` (non-empty string), ``timestamp``
(timezone-aware ``datetime``; it is converted to UTC), ``size`` (non-negative
integer number of bytes) and an optional ``pinned`` flag (default false).
Malformed artifacts or policies raise ``ValueError``/``TypeError``.

Buckets are computed from UTC calendar boundaries, so 00:00:00 UTC starts a new
hour, day, week (Monday) and month.  Ties on a timestamp are broken by name so
the same input always yields the same plan.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = ["RetentionPolicy", "Artifact", "RetentionPlan", "plan_retention"]

_GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many recent buckets of each granularity to keep, plus a latest floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest: int = 0

    def __post_init__(self) -> None:
        for name in (*_GRANULARITIES, "latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact considered for retention."""

    name: str
    timestamp: datetime
    size: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.timestamp, datetime):
            raise TypeError(f"timestamp of {self.name!r} must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError(f"timestamp of {self.name!r} must be timezone-aware")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise TypeError(f"size of {self.name!r} must be an integer")
        if self.size < 0:
            raise ValueError(f"size of {self.name!r} must be non-negative")
        if not isinstance(self.pinned, bool):
            raise TypeError(f"pinned of {self.name!r} must be a boolean")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: keep and prune sets, reasons and reclaimed bytes.

    ``keep`` and ``prune`` hold artifact names sorted newest first.
    ``reasons`` maps each kept name to the sorted rules that protected it
    (``hourly``, ``daily``, ``weekly``, ``monthly``, ``latest``, ``pinned``).
    ``reclaimed_bytes`` is the total size of the pruned artifacts.
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0
    kept_bytes: int = 0


def _bucket_keys(moment: datetime) -> dict[str, tuple[int, ...]]:
    """Return the calendar bucket identifier of ``moment`` for each granularity."""
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        "hourly": (moment.year, moment.month, moment.day, moment.hour),
        "daily": (moment.year, moment.month, moment.day),
        "weekly": (iso_year, iso_week),
        "monthly": (moment.year, moment.month),
    }


def _coerce_policy(policy: Any) -> RetentionPolicy:
    if policy is None:
        return RetentionPolicy()
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy or None")
    return policy


def _coerce_artifacts(artifacts: Iterable[Any]) -> list[Artifact]:
    if isinstance(artifacts, (str, bytes, Mapping)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of Artifact or mappings")
    result: list[Artifact] = []
    for item in artifacts:
        if isinstance(item, Artifact):
            result.append(item)
        elif isinstance(item, Mapping):
            result.append(
                Artifact(
                    name=item.get("name"),  # type: ignore[arg-type]
                    timestamp=item.get("timestamp"),  # type: ignore[arg-type]
                    size=item.get("size"),  # type: ignore[arg-type]
                    pinned=item.get("pinned", False),
                )
            )
        else:
            raise TypeError("each artifact must be an Artifact or a mapping")
    names = [artifact.name for artifact in result]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    return result


def plan_retention(
    artifacts: Iterable[Any],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    An empty input yields an empty plan.  Raises ``TypeError``/``ValueError``
    for malformed artifacts, duplicate names or invalid policies.
    """
    policy = _coerce_policy(policy)
    items = _coerce_artifacts(artifacts)

    # Newest first; ties broken by name for determinism.
    ordered = sorted(
        items,
        key=lambda a: (a.timestamp.astimezone(timezone.utc), a.name),
        reverse=True,
    )
    utc_times = {a.name: a.timestamp.astimezone(timezone.utc) for a in ordered}

    reasons: dict[str, set[str]] = {}

    def protect(name: str, rule: str) -> None:
        reasons.setdefault(name, set()).add(rule)

    for artifact in ordered:
        if artifact.pinned:
            protect(artifact.name, "pinned")
    for artifact in ordered[: policy.latest]:
        protect(artifact.name, "latest")

    limits = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for granularity in _GRANULARITIES:
        limit = limits[granularity]
        if limit == 0:
            continue
        seen_buckets: dict[tuple[int, ...], str] = {}
        for artifact in ordered:
            key = _bucket_keys(utc_times[artifact.name])[granularity]
            # ``ordered`` is newest first, so the first artifact per bucket is the newest.
            seen_buckets.setdefault(key, artifact.name)
        newest_buckets = sorted(seen_buckets.keys(), reverse=True)[:limit]
        for key in newest_buckets:
            protect(seen_buckets[key], granularity)

    keep = tuple(a.name for a in ordered if a.name in reasons)
    prune = tuple(a.name for a in ordered if a.name not in reasons)
    sizes = {a.name: a.size for a in ordered}
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(sorted(reasons[name])) for name in keep},
        reclaimed_bytes=sum(sizes[name] for name in prune),
        kept_bytes=sum(sizes[name] for name in keep),
    )
