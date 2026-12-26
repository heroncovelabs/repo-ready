"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` give the number of most
  recent UTC buckets (clock hour, calendar day, ISO week, calendar month) in
  which the newest artifact is retained;
- ``keep_latest`` is a safety floor: the newest N artifacts are always kept,
  even when every bucket count is zero;
- pinned artifacts are always kept, regardless of policy.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so artifacts produced in different zones are compared correctly.
Every kept artifact records the rules that retained it, and the plan reports
the bytes reclaimed by pruning.  ``verify_plan`` re-checks that no pinned or
protected artifact was ever marked for deletion.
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

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per GFS tier plus the latest-N safety floor."""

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
    """Outcome of :func:`plan_retention`, with both sets ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected(self) -> frozenset[str]:
        """Names kept by a safety rule (pin or latest-N floor)."""
        return frozenset(
            name
            for name, reasons in self.reasons.items()
            if REASON_PINNED in reasons or REASON_LATEST in reasons
        )


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    year, week, _ = moment.isocalendar()
    return (year, week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {size!r}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    _validate(items)
    ordered = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={a.name: tuple(reasons[a.name]) for a in keep},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    keep_names = {a.name for a in plan.keep}
    for artifact in plan.prune:
        if artifact.name in keep_names:
            raise ValueError(f"artifact {artifact.name!r} is both kept and pruned")
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} marked for deletion")
