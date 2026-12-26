"""GFS-style retention planning for timestamped build artifacts.

Each artifact is an :class:`Artifact` with a unique ``name``, a timezone-aware
``created_at`` datetime, a non-negative ``size_bytes`` and an optional
``pinned`` flag.  :func:`plan_retention` classifies every artifact into a keep
set or a prune set according to a :class:`RetentionPolicy`:

* hourly / daily / weekly / monthly counts keep the newest artifact of each of
  the N most recent UTC hour, UTC day, ISO week (Monday start) and calendar
  month buckets that contain artifacts;
* pinned artifacts are never pruned, and the ``min_latest`` newest artifacts
  are always kept as a safety floor, even when every count is zero.

Buckets are derived from the data itself (no wall clock), so the plan is
deterministic.  Timestamps are normalised to UTC before bucketing; naive
datetimes are rejected.  The plan reports reclaimed bytes and checks that no
protected artifact has been marked for deletion.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Hashable

REASON_PINNED = "pinned"
REASON_MIN_LATEST = "min_latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact eligible for retention."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per GFS tier plus the always-kept latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 3

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: keep/prune sets, reasons and byte totals."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0
    kept_bytes: int = 0
    protected: frozenset[str] = frozenset()


def _utc(created_at: datetime) -> datetime:
    if not isinstance(created_at, datetime) or created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be a timezone-aware datetime")
    return created_at.astimezone(timezone.utc)


def _bucket_keys(moment: datetime) -> dict[str, Hashable]:
    """Return the GFS bucket identifier of a UTC datetime for each tier."""
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        REASON_HOURLY: (moment.year, moment.month, moment.day, moment.hour),
        REASON_DAILY: (moment.year, moment.month, moment.day),
        REASON_WEEKLY: (iso_year, iso_week),
        REASON_MONTHLY: (moment.year, moment.month),
    }


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if not isinstance(artifact.name, str) or not artifact.name:
            raise ValueError("artifact name must be a non-empty string")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError("size_bytes must be a non-negative integer")
        _utc(artifact.created_at)
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None) -> RetentionPlan:
    """Classify artifacts into keep and prune sets under ``policy``.

    Raises ``ValueError`` for naive timestamps, duplicate names or invalid sizes,
    and ``RuntimeError`` if an internal invariant would delete a protected item.
    """
    policy = policy or RetentionPolicy()
    items = _validate(artifacts)
    # Newest first; name breaks ties so output is independent of input order.
    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    reasons: dict[str, set[str]] = {a.name: set() for a in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].add(REASON_PINNED)
    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.name].add(REASON_MIN_LATEST)

    tier_counts = {
        REASON_HOURLY: policy.hourly,
        REASON_DAILY: policy.daily,
        REASON_WEEKLY: policy.weekly,
        REASON_MONTHLY: policy.monthly,
    }
    for tier, count in tier_counts.items():
        if count == 0:
            continue
        seen_buckets: list[Hashable] = []
        for artifact in ordered:
            key = _bucket_keys(_utc(artifact.created_at))[tier]
            if key in seen_buckets:
                continue
            if len(seen_buckets) >= count:
                break
            seen_buckets.append(key)
            # Newest artifact in this bucket, because iteration is newest-first.
            reasons[artifact.name].add(tier)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for artifact in ordered:
        if reasons[artifact.name]:
            keep.append(artifact)
        else:
            prune.append(artifact)

    protected = frozenset(
        a.name for a in ordered if a.pinned or REASON_MIN_LATEST in reasons[a.name]
    )
    if any(a.name in protected for a in prune):
        raise RuntimeError("retention invariant violated: protected artifact marked for pruning")

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reasons={name: tuple(sorted(r)) for name, r in reasons.items() if r},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        kept_bytes=sum(a.size_bytes for a in keep),
        protected=protected,
    )


def verify_plan(plan: RetentionPlan) -> bool:
    """Return True when no pinned or protected artifact is marked for pruning."""
    pruned = {a.name for a in plan.prune}
    if pruned & plan.protected:
        return False
    return not any(a.pinned for a in plan.prune)
