"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` classifies artifacts into *keep* and *prune* sets using a
:class:`RetentionPolicy` with independent ``hourly``, ``daily``, ``weekly``
and ``monthly`` counts.  For each tier the newest artifact in each of the
``N`` most recent non-empty buckets is kept.  Buckets are computed in UTC:

- hourly: calendar hour;
- daily: calendar date;
- weekly: ISO year and week (weeks start on Monday);
- monthly: calendar year and month.

Two safety rules apply regardless of the tier counts, even when all of them
are zero:

- artifacts with ``pinned=True`` are always kept;
- the newest ``keep_latest`` artifacts (the safety floor) are always kept.

Pinned and safety-floor artifacts form the *protected* set.  The finished plan
is checked by :func:`verify_plan`, which raises if any protected artifact is
marked for deletion.  ``reclaimed_bytes`` is the total size of pruned
artifacts.

Timestamps must be timezone-aware; they are converted to UTC before
bucketing.  Ordering is newest first with the artifact name as a tie-breaker,
so identical input always yields an identical plan.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique name."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _bucket_hour(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _bucket_day(ts: datetime) -> Hashable:
    return ts.date()


def _bucket_week(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _bucket_month(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _bucket_hour),
    ("daily", _bucket_day),
    ("weekly", _bucket_week),
    ("monthly", _bucket_month),
)


def _to_utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use a timezone-aware datetime")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size_bytes {size!r}")
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = _validate(artifacts)
    utc = {artifact.name: _to_utc(artifact) for artifact in items}
    ordered = sorted(items, key=lambda a: (utc[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(utc[artifact.name])
            if bucket not in buckets:
                buckets.add(bucket)
                mark(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for pruning."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise ValueError(f"protected artifacts marked for deletion: {', '.join(unsafe)}")
