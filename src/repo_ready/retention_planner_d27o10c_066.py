"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a *keep* set and a *prune* set
using grandfather-father-son rules:

- ``hourly``: the newest artifact in each of the most recent ``hourly`` UTC
  hour buckets is kept;
- ``daily``: likewise for the most recent ``daily`` UTC calendar days;
- ``weekly``: likewise for the most recent ``weekly`` ISO weeks (Monday start,
  UTC);
- ``monthly``: likewise for the most recent ``monthly`` UTC calendar months.

Buckets are counted over the distinct buckets present in the input, newest
first, so the result depends only on the inputs and never on the wall clock.

Protection is applied on top of the GFS rules and can never be overridden:

- artifacts whose names are in ``pinned`` are always kept;
- the ``latest_n`` newest artifacts (by timestamp, then name) form a safety
  floor and are always kept, even when every retention count is zero.

Pinned artifacts do not consume GFS bucket slots.  ``RetentionPlan`` checks on
construction that no protected artifact is in the prune set, and reports the
total bytes that pruning would reclaim.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A named build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")
        # Normalise to UTC so that bucketing never depends on the source offset.
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """GFS bucket counts plus the latest-N safety floor (all must be >= 0)."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of a retention decision.

    ``keep`` and ``prune`` are sorted by ``(created_at, name)``.  ``protected``
    holds the names kept by pinning or the latest-N floor; it is always a
    subset of ``keep``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str] = frozenset()
    reclaimed_bytes: int = field(default=0)

    def __post_init__(self) -> None:
        keep_names = {a.name for a in self.keep}
        prune_names = {a.name for a in self.prune}
        if keep_names & prune_names:
            raise ValueError("an artifact is both kept and pruned")
        if self.protected - keep_names:
            raise ValueError("protected artifacts must be kept")
        if self.protected & prune_names:
            raise ValueError("a protected artifact was marked for deletion")
        expected = sum(a.size_bytes for a in self.prune)
        if self.reclaimed_bytes != expected:
            raise ValueError("reclaimed_bytes does not match pruned sizes")

    @property
    def prune_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.prune)

    @property
    def keep_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.keep)


def _hour_bucket(ts: datetime) -> tuple[int, int, int, int]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_bucket(ts: datetime) -> tuple[int, int, int]:
    return (ts.year, ts.month, ts.day)


def _week_bucket(ts: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = ts.isocalendar()
    return (iso_year, iso_week)


def _month_bucket(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


def _gfs_keepers(
    ordered: list[Artifact],
    count: int,
    bucket: Callable[[datetime], tuple],
) -> set[str]:
    """Newest artifact of each of the ``count`` most recent buckets.

    ``ordered`` must be sorted oldest-to-newest.
    """
    if count == 0:
        return set()
    newest_per_bucket: dict[tuple, Artifact] = {}
    for artifact in ordered:  # later entries overwrite: newest wins
        newest_per_bucket[bucket(artifact.created_at)] = artifact
    recent = sorted(newest_per_bucket, reverse=True)[:count]
    return {newest_per_bucket[key].name for key in recent}


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Decide which artifacts to keep and which to prune.

    Raises ``ValueError`` on duplicate artifact names or pinned names that do
    not match any artifact.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    pinned_set = set(pinned)
    unknown_pins = pinned_set - set(names)
    if unknown_pins:
        raise ValueError(f"pinned names not found: {sorted(unknown_pins)}")

    ordered = sorted(items, key=lambda a: (a.created_at, a.name))

    newest_first = list(reversed(ordered))
    floor = {a.name for a in newest_first[: policy.latest_n]}
    protected = pinned_set | floor

    candidates = [a for a in ordered if a.name not in pinned_set]
    gfs: set[str] = set()
    gfs |= _gfs_keepers(candidates, policy.hourly, _hour_bucket)
    gfs |= _gfs_keepers(candidates, policy.daily, _day_bucket)
    gfs |= _gfs_keepers(candidates, policy.weekly, _week_bucket)
    gfs |= _gfs_keepers(candidates, policy.monthly, _month_bucket)

    keep_names = protected | gfs
    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)
    reclaimed = sum(a.size_bytes for a in prune)
    return RetentionPlan(
        keep=keep,
        prune=prune,
        protected=frozenset(protected),
        reclaimed_bytes=reclaimed,
    )
