"""GFS (hourly/daily/weekly/monthly) retention planning for timestamped artifacts.

``plan_retention`` classifies build artifacts into a ``keep`` set and a
``prune`` set.  Each artifact carries a timezone-aware timestamp; all bucket
boundaries are computed in UTC.  For each tier the planner keeps the newest
artifact of each of the most recent *N* distinct buckets:

- hourly:  distinct (year, month, day, hour) buckets;
- daily:   distinct calendar dates;
- weekly:  distinct ISO weeks (Monday through Sunday);
- monthly: distinct (year, month) buckets.

On top of the tiers, two protections always apply, even when every tier count
is zero:

- artifacts named in ``pinned`` are never pruned;
- the newest ``min_latest`` artifacts (the latest-N safety floor) are never
  pruned.

The planner only decides; it never touches the filesystem.  Inputs are not
mutated and results are deterministic: ties on identical timestamps are broken
by artifact name.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Callable

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "bucket_keys",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    ``size_bytes`` is the on-disk size used for reclamation accounting.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many distinct buckets of each tier to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` partition the artifact names, each sorted by
    timestamp (oldest first) then name.  ``reasons`` maps each kept name to the
    sorted protections that retained it (``pinned``, ``latest``, ``hourly``,
    ``daily``, ``weekly``, ``monthly``).
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    kept_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _hour_key(dt: datetime) -> tuple[int, int, int, int]:
    return (dt.year, dt.month, dt.day, dt.hour)


def _day_key(dt: datetime) -> date:
    return dt.date()


def _week_key(dt: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = dt.isocalendar()
    return (iso_year, iso_week)


def _month_key(dt: datetime) -> tuple[int, int]:
    return (dt.year, dt.month)


_TIER_KEYS: dict[str, Callable[[datetime], object]] = {
    "hourly": _hour_key,
    "daily": _day_key,
    "weekly": _week_key,
    "monthly": _month_key,
}


def bucket_keys(created_at: datetime, tier: str) -> object:
    """Return the UTC bucket identifier of ``created_at`` for ``tier``.

    ``tier`` is one of ``hourly``, ``daily``, ``weekly``, ``monthly``.  Naive
    datetimes are rejected.
    """
    if tier not in _TIER_KEYS:
        raise ValueError(f"unknown tier {tier!r}")
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    return _TIER_KEYS[tier](created_at.astimezone(timezone.utc))


def _sort_key(artifact: Artifact) -> tuple[datetime, str]:
    return (artifact.created_at, artifact.name)


def _tier_selection(
    artifacts: Sequence[Artifact], tier: str, count: int
) -> set[str]:
    """Names of the newest artifact in each of the ``count`` most recent buckets."""
    if count == 0:
        return set()
    key_fn = _TIER_KEYS[tier]
    newest_per_bucket: dict[object, Artifact] = {}
    for artifact in artifacts:
        key = key_fn(artifact.created_at)
        current = newest_per_bucket.get(key)
        if current is None or _sort_key(artifact) > _sort_key(current):
            newest_per_bucket[key] = artifact
    chosen = sorted(newest_per_bucket, reverse=True)[:count]
    return {newest_per_bucket[key].name for key in chosen}


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Pinned names that do not match any artifact are ignored.  Duplicate
    artifact names raise ``ValueError``.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")
    pinned_set = set(pinned)

    ordered = sorted(items, key=_sort_key)

    reasons: dict[str, set[str]] = {}

    def protect(name: str, reason: str) -> None:
        reasons.setdefault(name, set()).add(reason)

    for name in pinned_set:
        if name in names:
            protect(name, "pinned")

    if policy.min_latest:
        for artifact in ordered[-policy.min_latest:]:
            protect(artifact.name, "latest")

    for tier in ("hourly", "daily", "weekly", "monthly"):
        for name in _tier_selection(ordered, tier, getattr(policy, tier)):
            protect(name, tier)

    keep_names = set(reasons)
    keep = tuple(a.name for a in ordered if a.name in keep_names)
    prune = tuple(a.name for a in ordered if a.name not in keep_names)

    sizes = {a.name: a.size_bytes for a in items}
    reclaimed = sum(sizes[name] for name in prune)
    kept_bytes = sum(sizes[name] for name in keep)

    # Defensive invariant: protected artifacts must never be marked for deletion.
    protected = pinned_set & set(names)
    if protected & set(prune):
        raise RuntimeError("pinned artifact selected for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed,
        kept_bytes=kept_bytes,
        reasons={name: tuple(sorted(r)) for name, r in reasons.items()},
    )
