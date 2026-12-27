"""Plan GFS (grandfather-father-son) retention for timestamped build artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set.

- Hourly, daily, weekly and monthly counts keep the newest artifact in each of
  the most recent N UTC buckets of that granularity.  Buckets are calendar
  hours, calendar days, ISO weeks (Monday start) and calendar months, all in
  UTC.
- Pinned artifacts are always kept.
- The ``min_latest`` newest artifacts are always kept, even when every tier
  count is zero.  This is the safety floor.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected rather than guessed at.  Reclaimed bytes are the sum of
sizes of artifacts marked for pruning, and the plan refuses to exist if any
protected artifact was marked for deletion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable

TIERS = ("hourly", "daily", "weekly", "monthly")

REASON_PINNED = "pinned"
REASON_MIN_LATEST = "min_latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and stamped with ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")
        # Normalise to UTC so bucketing is always done in UTC.
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in (*TIERS, "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: which artifacts to keep and which to prune."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total bytes freed if every artifact in ``prune`` is deleted."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        """Total bytes still occupied by kept artifacts."""
        return sum(a.size_bytes for a in self.keep)


def _bucket_key(tier: str, ts: datetime) -> tuple[int, ...]:
    if tier == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if tier == "daily":
        return (ts.year, ts.month, ts.day)
    if tier == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    if tier == "monthly":
        return (ts.year, ts.month)
    raise ValueError(f"unknown tier {tier!r}")


def _tier_keepers(ordered: list[Artifact], tier: str, count: int) -> set[str]:
    """Names of the newest artifact in each of the ``count`` newest buckets."""
    if count == 0:
        return set()
    chosen: set[str] = set()
    seen: list[tuple[int, ...]] = []
    for artifact in ordered:  # newest first
        key = _bucket_key(tier, artifact.created_at)
        if key in seen:
            continue
        seen.append(key)
        chosen.add(artifact.name)
        if len(seen) == count:
            break
    return chosen


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so the plan is deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in items}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.name].append(REASON_MIN_LATEST)

    for tier in TIERS:
        for name in _tier_keepers(ordered, tier, getattr(policy, tier)):
            reasons[name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])

    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(r) for name, r in reasons.items() if r},
    )
    protected = {a.name for a in items if a.pinned} | {
        a.name for a in ordered[: policy.min_latest]
    }
    _assert_protected_kept(protected, plan)
    return plan


def _assert_protected_kept(protected: set[str], plan: RetentionPlan) -> None:
    """Raise if any pinned or latest-N protected artifact is marked for deletion."""
    leaked = protected & {a.name for a in plan.prune}
    if leaked:
        raise RuntimeError(f"protected artifacts marked for deletion: {sorted(leaked)}")
