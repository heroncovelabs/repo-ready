"""Plan which timestamped build artifacts to keep under a GFS retention policy.

GFS means *grandfather-father-son*: keep the newest artifact of each of the
most recent ``hourly`` hours, ``daily`` days, ``weekly`` ISO weeks and
``monthly`` calendar months that contain at least one artifact.  Buckets are
computed in UTC, so timestamps carrying other offsets are converted first.

Some artifacts are protected regardless of the counts:

- every artifact with ``pinned=True``;
- the ``min_latest`` newest artifacts (a safety floor, default 1).

``plan_retention`` never marks a protected artifact for deletion.  It returns
a :class:`RetentionPlan` whose ``keep`` and ``prune`` tuples hold artifact
names (newest first), the ``reclaimed_bytes`` that pruning frees and, for every
kept artifact, the ``reasons`` it was kept (``pinned``, ``latest``, ``hourly``,
``daily``, ``weekly`` or ``monthly``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``.

    ``created_at`` must be timezone-aware; ``size_bytes`` is a non-negative
    integer; ``pinned`` marks an artifact that must never be pruned.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"{self.name}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"{self.name}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"{self.name}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"{self.name}: size_bytes must be >= 0")
        if not isinstance(self.pinned, bool):
            raise TypeError(f"{self.name}: pinned must be a bool")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`.

    ``keep`` and ``prune`` are artifact names ordered newest first.
    ``reclaimed_bytes`` is the total size of the pruned artifacts.
    ``reasons`` maps each kept name to the reasons it is kept.
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _hour_key(moment: datetime) -> tuple[int, int, int, int]:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> tuple[int, int, int]:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_key(moment: datetime) -> tuple[int, int]:
    return (moment.year, moment.month)


_BUCKETS: tuple[tuple[str, Callable[[datetime], Any]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _validate_artifacts(artifacts: Iterable[Any]) -> list[Artifact]:
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of Artifact objects")
    items = list(artifacts)
    for item in items:
        if not isinstance(item, Artifact):
            raise TypeError("artifacts must contain only Artifact objects")
    names = [item.name for item in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    return items


def plan_retention(
    artifacts: Iterable[Artifact],
    *,
    hourly: int = 0,
    daily: int = 0,
    weekly: int = 0,
    monthly: int = 0,
    min_latest: int = 1,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under a GFS policy.

    Each of ``hourly``, ``daily``, ``weekly`` and ``monthly`` is the number of
    most recent distinct UTC buckets (hours, days, ISO weeks, months) whose
    newest artifact is kept.  The ``min_latest`` newest artifacts and every
    pinned artifact are always kept.

    Raises ``TypeError`` for non-integer counts or non-Artifact items and
    ``ValueError`` for negative counts, duplicate names or naive timestamps.
    """
    counts = {
        "hourly": _count("hourly", hourly),
        "daily": _count("daily", daily),
        "weekly": _count("weekly", weekly),
        "monthly": _count("monthly", monthly),
    }
    floor = _count("min_latest", min_latest)
    items = _validate_artifacts(artifacts)

    ordered = sorted(items, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for artifact in ordered[:floor]:
        reasons[artifact.name].append("latest")
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")

    for label, key_of in _BUCKETS:
        limit = counts[label]
        if limit == 0:
            continue
        seen: set[Any] = set()
        for artifact in ordered:
            moment = artifact.created_at.astimezone(timezone.utc)
            key = key_of(moment)
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen.add(key)
            reasons[artifact.name].append(label)

    keep = tuple(a.name for a in ordered if reasons[a.name])
    prune = tuple(a.name for a in ordered if not reasons[a.name])
    reclaimed = sum(a.size_bytes for a in ordered if not reasons[a.name])
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed,
        reasons={name: tuple(values) for name, values in reasons.items() if values},
    )
