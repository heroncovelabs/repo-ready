"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into keep and prune sets.  For each granularity
(hourly, daily, weekly, monthly) the newest artifact in each of the most
recent ``N`` buckets is kept.  Buckets are computed in UTC; weeks follow
ISO-8601 (Monday start).  Pinned artifacts and the latest ``keep_latest``
artifacts are always kept, regardless of the bucket counts.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"

PROTECTED_REASONS = frozenset({REASON_PINNED, REASON_LATEST})


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; timezone-aware required")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected_names(self) -> frozenset[str]:
        return frozenset(
            name for name, reasons in self.reasons.items() if PROTECTED_REASONS.intersection(reasons)
        )


def _hour_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> Hashable:
    return ts.date()


def _week_key(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _month_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_BUCKETS: tuple[tuple[str, str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", REASON_HOURLY, _hour_key),
    ("daily", REASON_DAILY, _day_key),
    ("weekly", REASON_WEEKLY, _week_key),
    ("monthly", REASON_MONTHLY, _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for attr, reason, bucket_key in _BUCKETS:
        limit = getattr(policy, attr)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(reason)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(r) for name, r in reasons.items() if r},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy) -> None:
    """Raise ``ValueError`` if the plan would delete a pinned or protected artifact."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    keep_names = {a.name for a in plan.keep}
    prune_names = {a.name for a in plan.prune}

    overlap = keep_names & prune_names
    if overlap:
        raise ValueError(f"artifacts both kept and pruned: {sorted(overlap)}")
    missing = {a.name for a in ordered} - keep_names - prune_names
    if missing:
        raise ValueError(f"artifacts missing from plan: {sorted(missing)}")

    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    violations = protected & prune_names
    if violations:
        raise ValueError(f"protected artifacts marked for deletion: {sorted(violations)}")
