"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are grouped into hourly, daily, weekly (ISO week) and monthly
buckets computed in UTC.  For each tier the newest artifact of each of the
``N`` most recent non-empty buckets is kept; the tiers are independent and
their selections are combined.  Two safety rules always apply on top of the
policy, even when every tier count is zero:

* pinned artifacts are never pruned;
* the ``keep_latest`` newest artifacts form a safety floor and are never
  pruned.

:func:`plan_retention` returns a :class:`RetentionPlan` with the keep and
prune sets, the reasons each artifact was kept, and the bytes reclaimed by
pruning.  :func:`verify_plan` re-checks that no pinned or protected artifact
is marked for deletion and is run on every plan before it is returned.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``.

    ``created_at`` must be timezone-aware; it is normalized to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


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
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`; lists are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names.
    """
    ordered = sorted(artifacts, key=lambda item: (item.created_at, item.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(tier)

    protected = frozenset(
        name for name, why in reasons.items() if "pinned" in why or "latest" in why
    )
    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a pinned or protected artifact."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(f"plan prunes protected artifacts: {', '.join(unsafe)}")
