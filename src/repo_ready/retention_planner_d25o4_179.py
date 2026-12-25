"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into a keep set and a prune
set.  Every timestamp must be timezone-aware; it is normalised to UTC before
bucketing so the plan does not depend on the zone an artifact was recorded in.

Buckets are UTC calendar hours, UTC days, ISO weeks and calendar months.  For
each granularity with a count of ``n``, the newest artifact of each of the
``n`` most recent non-empty buckets is kept.  An artifact may be retained by
several rules at once; the plan records every reason.

Two safety rules apply regardless of the counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts (the safety floor) are always kept.

Pinned and floor artifacts are *protected*.  Before a plan is returned,
:func:`verify_plan` checks that keep and prune partition the input and that no
protected artifact is marked for deletion, raising ``ValueError`` otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]

REASON_PINNED = "pinned"
REASON_FLOOR = "latest"


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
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
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def _to_utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use a timezone-aware datetime")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} must have a non-negative integer size_bytes")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    utc = {artifact.name: _to_utc(artifact) for artifact in artifacts}
    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=lambda a: utc[a.name], reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_FLOOR)
    protected = frozenset(name for name, why in reasons.items() if why)

    for rule, bucket_of in _BUCKETS:
        limit = getattr(policy, rule)
        filled: set[Hashable] = set()
        for artifact in ordered:
            if len(filled) >= limit:
                break
            bucket = bucket_of(utc[artifact.name])
            if bucket not in filled:
                filled.add(bucket)
                reasons[artifact.name].append(rule)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, artifacts)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Sequence[Artifact]) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a protected artifact or loses track of one."""
    keep_names = {artifact.name for artifact in plan.keep}
    prune_names = {artifact.name for artifact in plan.prune}
    if keep_names & prune_names:
        raise ValueError(f"artifacts both kept and pruned: {sorted(keep_names & prune_names)}")
    if keep_names | prune_names != {artifact.name for artifact in artifacts}:
        raise ValueError("plan does not partition the input artifacts")
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise ValueError(f"protected artifacts marked for deletion: {unsafe}")
