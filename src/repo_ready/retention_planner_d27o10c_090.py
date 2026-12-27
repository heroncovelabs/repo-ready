"""GFS (hourly/daily/weekly/monthly) retention planning for timestamped artifacts.

``plan_retention`` classifies build artifacts into a ``keep`` set and a
``prune`` set without touching the filesystem.  Keep rules are unioned:

- **latest-N floor**: the ``min_latest`` newest artifacts are always kept,
  even when every retention count is zero;
- **pinned**: artifacts with ``pinned=True`` are always kept;
- **hourly / daily / weekly / monthly**: for each granularity the newest
  artifact of each of the most recent ``N`` distinct UTC buckets is kept.
  Buckets are UTC hour, UTC calendar day, ISO week (Monday start, UTC) and
  UTC calendar month.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing, so the same instant always lands in the same bucket.  Naive
datetimes are rejected rather than guessed at.

Reclaimed bytes are the sum of ``size_bytes`` over the prune set.  The plan
never marks a pinned or floor-protected artifact for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]

_UTC = timezone.utc


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, label) < 0:
                raise ValueError(f"{label} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: which artifacts to keep, which to prune, and why."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, frozenset[str]] = field(default_factory=dict)


def _hour_key(ts: datetime) -> tuple[int, int, int, int]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, int, int]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = ts.isocalendar()
    return (iso_year, iso_week)


def _month_key(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


_GRANULARITIES: tuple[tuple[str, str, Callable[[datetime], tuple]], ...] = (
    ("hourly", "hourly", _hour_key),
    ("daily", "daily", _day_key),
    ("weekly", "weekly", _week_key),
    ("monthly", "monthly", _month_key),
)


def _keep_newest_buckets(
    ordered: list[Artifact], key: Callable[[datetime], tuple], count: int
) -> set[str]:
    """Keep the newest artifact of each of the ``count`` newest distinct buckets.

    ``ordered`` must be sorted newest first.
    """
    if count <= 0:
        return set()
    chosen: dict[tuple, str] = {}
    for art in ordered:
        bucket = key(art.created_at.astimezone(_UTC))
        if bucket not in chosen:
            if len(chosen) >= count:
                break
            chosen[bucket] = art.name
    return set(chosen.values())


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)

    names = [a.name for a in items]
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"duplicate artifact names: {dupes}")

    # Newest first; name as a tie-breaker keeps the plan deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at.astimezone(_UTC), a.name), reverse=True)

    reasons: dict[str, set[str]] = {a.name: set() for a in ordered}

    for art in ordered[: policy.min_latest]:
        reasons[art.name].add("latest")
    for art in ordered:
        if art.pinned:
            reasons[art.name].add("pinned")

    for tag, _label, key in _GRANULARITIES:
        count = getattr(policy, tag)
        for name in _keep_newest_buckets(ordered, key, count):
            reasons[name].add(tag)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for art in ordered:
        (keep if reasons[art.name] else prune).append(art)

    # Invariant: protected artifacts can never be pruned.
    for art in prune:
        if art.pinned:
            raise AssertionError(f"pinned artifact {art.name!r} marked for pruning")

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={name: frozenset(tags) for name, tags in reasons.items() if tags},
    )
