"""GFS-style retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son rules: for each of the hourly, daily, weekly and monthly
granularities the newest artifact in each of the most recent ``N`` distinct
UTC buckets is kept.  Two protections always override the counts:

- pinned artifacts (``Artifact.pinned`` or a name listed in ``pins``) are kept;
- the ``min_latest`` newest artifacts are kept as a safety floor, even when all
  retention counts are zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing,
so bucket boundaries are UTC hour, UTC date, ISO week (Monday start) and
calendar month.  Naive datetimes are rejected rather than guessed at.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionError",
    "plan_retention",
    "reclaimed_bytes",
]


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 3

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise RetentionError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    protected: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if any(a.pinned or a.name in self.protected for a in self.prune):
            raise RetentionError("internal error: protected artifact marked for pruning")


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    utc = ts.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pins: Iterable[str] = (),
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    pinned_names = frozenset(pins)
    # Newest first; name as a deterministic tie-breaker.
    ordered = sorted(items, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    keep_ids: set[int] = set()
    for idx, art in enumerate(ordered):
        if idx < policy.min_latest or art.pinned or art.name in pinned_names:
            keep_ids.add(idx)

    counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for granularity, count in counts.items():
        if count == 0:
            continue
        seen: list[tuple[int, ...]] = []
        for idx, art in enumerate(ordered):
            key = _bucket_keys(art.created_at)[granularity]
            if key in seen:
                continue
            # ``ordered`` is newest first, so the first hit per bucket is its newest member.
            seen.append(key)
            keep_ids.add(idx)
            if len(seen) >= count:
                break

    keep = tuple(a for i, a in enumerate(ordered) if i in keep_ids)
    prune = tuple(a for i, a in enumerate(ordered) if i not in keep_ids)
    protected = frozenset(a.name for a in ordered if a.pinned or a.name in pinned_names)
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed_bytes(prune),
        protected=protected,
    )


def reclaimed_bytes(artifacts: Iterable[Artifact]) -> int:
    """Total size in bytes of ``artifacts``."""
    return sum(a.size_bytes for a in artifacts)
