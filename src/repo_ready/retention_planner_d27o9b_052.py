"""GFS (hourly/daily/weekly/monthly) retention planning for timestamped artifacts.

``plan_retention`` classifies build artifacts into a *keep* set and a *prune*
set.  Each artifact carries a timezone-aware creation timestamp; timestamps are
normalised to UTC before bucketing.  For each tier, the newest artifact of each
of the most recent ``N`` distinct buckets is kept (hour, UTC day, ISO week
starting Monday, calendar month).

Protection is applied on top of the tier counts:

- pinned artifacts are always kept;
- the ``latest_n`` newest artifacts are always kept (safety floor), even when
  every tier count is zero.

The plan reports the names kept and pruned, the protected names, and the number
of bytes reclaimed by pruning.  Nothing is deleted by this module.
"""

from __future__ import annotations

from collections.abc import Iterable, Callable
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
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware.  ``pinned`` artifacts are never pruned.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted by name.  ``protected`` lists artifacts that
    are kept regardless of tier counts (pinned or within the latest-N floor).
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    protected: tuple[str, ...]
    reclaimed_bytes: int
    kept_bytes: int = 0
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _hour_key(ts: datetime) -> tuple[int, int, int, int]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, int, int]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = ts.isocalendar()
    return (iso_year, iso_week)


def _month_key(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


_TIERS: tuple[tuple[str, str, Callable[[datetime], tuple]], ...] = (
    ("hourly", "hourly", _hour_key),
    ("daily", "daily", _day_key),
    ("weekly", "weekly", _week_key),
    ("monthly", "monthly", _month_key),
)


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")

    # Newest first; name breaks ties so the result is deterministic.
    ordered = sorted(
        ((a.created_at.astimezone(timezone.utc), a) for a in items),
        key=lambda pair: (pair[0], pair[1].name),
        reverse=True,
    )

    reasons: dict[str, set[str]] = {a.name: set() for a in items}
    selected: set[str] = set()

    # Safety floor and pins: always kept.
    for _, a in ordered[: policy.latest_n]:
        reasons[a.name].add("latest_n")
        selected.add(a.name)
    for _, a in ordered:
        if a.pinned:
            reasons[a.name].add("pinned")
            selected.add(a.name)
    protected = set(selected)

    # GFS tiers: newest artifact in each of the most recent N buckets.
    for tier_name, _, key_fn in _TIERS:
        limit = getattr(policy, tier_name)
        if limit == 0:
            continue
        seen: set[tuple] = set()
        for ts, a in ordered:
            key = key_fn(ts)
            if key in seen:
                continue
            seen.add(key)
            reasons[a.name].add(tier_name)
            selected.add(a.name)
            if len(seen) >= limit:
                break

    keep = sorted(selected)
    prune = sorted(n for n in names if n not in selected)

    by_name = {a.name: a for a in items}
    # Invariant: protected artifacts are never marked for deletion.
    for name in protected:
        if name in prune:  # pragma: no cover - defensive
            raise RuntimeError(f"protected artifact {name!r} marked for pruning")
    for name in prune:
        if by_name[name].pinned:  # pragma: no cover - defensive
            raise RuntimeError(f"pinned artifact {name!r} marked for pruning")

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        protected=tuple(sorted(protected)),
        reclaimed_bytes=sum(by_name[n].size_bytes for n in prune),
        kept_bytes=sum(by_name[n].size_bytes for n in keep),
        reasons={n: tuple(sorted(r)) for n, r in sorted(reasons.items()) if r},
    )
