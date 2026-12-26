"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a *keep* set and a *prune* set
using grandfather-father-son buckets (all evaluated in UTC):

- ``hourly``  – newest artifact in each of the N most recent distinct hours;
- ``daily``   – newest artifact in each of the N most recent distinct dates;
- ``weekly``  – newest artifact in each of the N most recent ISO weeks
  (weeks start on Monday);
- ``monthly`` – newest artifact in each of the N most recent calendar months.

On top of the buckets, two protections always apply, even when every count is
zero:

- every artifact marked ``pinned`` is kept;
- the ``min_latest`` newest artifacts are kept (safety floor).

Nothing is deleted by this module; it only reports what would be pruned and
how many bytes that would reclaim.  Timestamps must be timezone-aware; naive
datetimes are rejected rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and safety floor. All values must be non-negative ints."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` partition the input names."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    protected: tuple[str, ...] = field(default=())


def _hour_key(ts: datetime) -> tuple[int, int, int, int]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, int, int]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = ts.isocalendar()
    return (iso_year, iso_week)


def _month_key(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


def _bucket_keep(
    ordered: list[Artifact],
    count: int,
    key_fn: Callable[[datetime], Hashable],
) -> set[str]:
    """Keep the newest artifact of each of the ``count`` most recent buckets.

    ``ordered`` must be sorted newest-first.
    """
    keep: set[str] = set()
    if count == 0:
        return keep
    seen: set = set()
    for art in ordered:
        key = key_fn(art.created_at)
        if key in seen:
            continue
        seen.add(key)
        keep.add(art.name)
        if len(seen) >= count:
            break
    return keep


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.  The result is
    deterministic regardless of input order.  Before returning, the plan is
    checked so that no pinned or floor-protected artifact is marked for
    deletion; a violation raises ``RuntimeError`` instead of returning a plan.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)

    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")

    # Normalise timestamps to UTC so bucket boundaries are UTC-based.
    utc_ordered = [
        Artifact(a.name, a.created_at.astimezone(timezone.utc), a.size_bytes, a.pinned)
        for a in items
    ]
    # Newest first; name is a stable tie-breaker for identical timestamps.
    utc_ordered.sort(key=lambda a: (a.created_at, a.name), reverse=True)

    pinned = {a.name for a in utc_ordered if a.pinned}
    floor = {a.name for a in utc_ordered[: policy.min_latest]}
    protected = pinned | floor

    keep = set(protected)
    keep |= _bucket_keep(utc_ordered, policy.hourly, _hour_key)
    keep |= _bucket_keep(utc_ordered, policy.daily, _day_key)
    keep |= _bucket_keep(utc_ordered, policy.weekly, _week_key)
    keep |= _bucket_keep(utc_ordered, policy.monthly, _month_key)

    prune_items = [a for a in utc_ordered if a.name not in keep]
    prune_names = tuple(a.name for a in prune_items)

    if protected & set(prune_names):  # pragma: no cover - defensive invariant
        raise RuntimeError("retention plan would delete a protected artifact")

    return RetentionPlan(
        keep=tuple(a.name for a in utc_ordered if a.name in keep),
        prune=prune_names,
        reclaimed_bytes=sum(a.size_bytes for a in prune_items),
        protected=tuple(a.name for a in utc_ordered if a.name in protected),
    )
