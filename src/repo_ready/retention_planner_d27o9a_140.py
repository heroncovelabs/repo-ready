"""GFS-style retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into a ``keep`` and a ``prune`` set
using grandfather-father-son tiers:

- ``hourly``: the newest artifact in each of the most recent N UTC hours;
- ``daily``: the newest artifact in each of the most recent N UTC days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks;
- ``monthly``: the newest artifact in each of the most recent N UTC months.

Independently of the tiers, the following are always kept:

- every artifact marked ``pinned``;
- the ``min_latest`` newest artifacts (safety floor), even when every tier
  count is zero.

Pinned artifacts do not consume bucket slots, so pinning never reduces what
the tiers retain for unpinned artifacts.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
timestamps are rejected rather than guessed at.  ``reclaimed_bytes`` is the
total size of the prune set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact."""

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
        # Normalise to UTC so bucketing is independent of the input offset.
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Counts of buckets to keep per tier, plus the latest-N safety floor."""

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
    """Result of planning. ``keep`` and ``prune`` are sorted newest first."""

    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reasons: Dict[str, str] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _bucket_keys(ts: datetime) -> Dict[str, Tuple[int, ...]]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify artifacts into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so the result is deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)

    reasons: Dict[str, str] = {}
    keep_names: set = set()

    for a in ordered:
        if a.pinned:
            keep_names.add(a.name)
            reasons[a.name] = "pinned"

    floor_names = {a.name for a in ordered[: policy.min_latest]}
    for a in ordered[: policy.min_latest]:
        keep_names.add(a.name)
        reasons.setdefault(a.name, "latest-floor")

    counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for tier, limit in counts.items():
        if limit == 0:
            continue
        seen: Dict[Tuple[int, ...], None] = {}
        for a in ordered:
            if a.pinned:
                continue
            key = _bucket_keys(a.created_at)[tier]
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen[key] = None
            keep_names.add(a.name)
            reasons.setdefault(a.name, f"{tier}")

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)
    for a in prune:
        reasons[a.name] = "pruned"

    # Invariant: protected artifacts are never marked for deletion.
    protected = {a.name for a in items if a.pinned} | floor_names
    for a in prune:
        if a.name in protected:
            raise AssertionError(f"protected artifact {a.name!r} marked for pruning")

    return RetentionPlan(keep=keep, prune=prune, reasons=reasons)
