"""Plan which timestamped build artifacts to keep under GFS-style retention.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune``
set using a grandfather-father-son scheme over UTC calendar buckets:

- ``hourly``: newest artifact in each of the most recent N distinct UTC hours;
- ``daily``: newest artifact in each of the most recent N UTC dates;
- ``weekly``: newest artifact in each of the most recent N ISO weeks (Monday
  start, UTC);
- ``monthly``: newest artifact in each of the most recent N UTC months.

Independently of the counts, the plan always keeps:

- every artifact marked ``pinned``; and
- the ``min_latest`` newest artifacts (a safety floor, which may be zero).

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps are rejected rather than guessed. The plan never marks a
pinned or floor-protected artifact for deletion, and ``reclaimed_bytes`` is the
sum of sizes of the artifacts in ``prune``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final

UTC: Final = timezone.utc


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``; ``created_at`` must be tz-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; timezone-aware required")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per granularity plus the always-kept latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: names kept/pruned, reclaimed bytes, and per-name reasons."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    reasons: dict[str, str] = field(default_factory=dict, compare=False)


def _hour_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_GRANULARITIES: tuple[tuple[str, str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", "hourly", _hour_key),
    ("daily", "daily", _day_key),
    ("weekly", "weekly", _week_key),
    ("monthly", "monthly", _month_key),
)


def _select_buckets(
    newest_first: Iterable[Artifact], count: int, key: Callable[[datetime], Hashable]
) -> list[Artifact]:
    """Return the newest artifact of each of the ``count`` most recent buckets."""
    selected: list[Artifact] = []
    seen: set[Hashable] = set()
    if count == 0:
        return selected
    for artifact in newest_first:
        bucket = key(artifact.created_at.astimezone(UTC))
        if bucket in seen:
            continue
        seen.add(bucket)
        selected.append(artifact)
        if len(selected) == count:
            break
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    newest_first = sorted(items, key=lambda a: (a.created_at.astimezone(UTC), a.name), reverse=True)
    reasons: dict[str, str] = {}

    for artifact in items:
        if artifact.pinned:
            reasons[artifact.name] = "pinned"
    for artifact in newest_first[: policy.min_latest]:
        reasons.setdefault(artifact.name, "latest-floor")

    counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for label, count_name, key in _GRANULARITIES:
        for artifact in _select_buckets(newest_first, counts[count_name], key):
            reasons.setdefault(artifact.name, label)

    keep_names = set(reasons)
    keep = tuple(a.name for a in newest_first if a.name in keep_names)
    prune_items = [a for a in newest_first if a.name not in keep_names]
    prune = tuple(a.name for a in prune_items)
    reclaimed = sum(a.size_bytes for a in prune_items)

    # Safety invariant: protected artifacts can never be scheduled for deletion.
    for artifact in items:
        if artifact.pinned and artifact.name in prune:
            raise AssertionError(f"pinned artifact {artifact.name!r} marked for pruning")

    return RetentionPlan(keep=keep, prune=prune, reclaimed_bytes=reclaimed, reasons=reasons)


__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]
