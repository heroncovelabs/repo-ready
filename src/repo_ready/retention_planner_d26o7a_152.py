"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Given a list of artifacts and a :class:`RetentionPolicy`, :func:`plan_retention`
splits them into keep and prune sets.  For each granularity (hourly, daily,
weekly, monthly) the newest artifact of each of the N most recent buckets that
contain artifacts is kept.  Buckets are computed in UTC: hours and days are
calendar UTC hours/days, weeks are ISO weeks (Monday start), months are
calendar months.

Two safety rules always apply, even when every retention count is zero:

* pinned artifacts are never pruned;
* the ``keep_latest`` newest artifacts are never pruned.

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact can never be produced.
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

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    REASON_HOURLY: lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    REASON_DAILY: lambda ts: ts.date(),
    REASON_WEEKLY: lambda ts: ts.isocalendar()[:2],
    REASON_MONTHLY: lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per granularity plus a latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (REASON_HOURLY, REASON_DAILY, REASON_WEEKLY, REASON_MONTHLY, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention policy: {name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for reason, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, reason)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(reason)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"artifact {artifact.name!r} is protected but marked for deletion")
    keep_names = {artifact.name for artifact in plan.keep}
    if keep_names & {artifact.name for artifact in plan.prune}:
        raise ValueError("an artifact cannot be both kept and pruned")
