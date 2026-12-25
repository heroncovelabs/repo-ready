"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets.  For each enabled
period (hourly, daily, weekly, monthly) the newest artifact of each of the
most recent ``N`` distinct UTC buckets is kept.  Buckets are computed in UTC:
hours and days on the calendar, weeks by ISO week (Monday start), and months
by calendar month.

Two safety rules always apply, regardless of the period counts:

* pinned artifacts are never pruned, and
* the newest ``keep_latest`` artifacts are never pruned.

After classification the plan is verified so that no pinned or protected
artifact is ever marked for deletion; a violation raises
:class:`RetentionSafetyError` instead of returning an unsafe plan.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_Bucket = tuple[int, ...]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a timezone-aware timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per period plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def keep_names(self) -> frozenset[str]:
        return frozenset(artifact.name for artifact in self.keep)

    @property
    def prune_names(self) -> frozenset[str]:
        return frozenset(artifact.name for artifact in self.prune)


def _hour_bucket(moment: datetime) -> _Bucket:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> _Bucket:
    return (moment.year, moment.month, moment.day)


def _week_bucket(moment: datetime) -> _Bucket:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_bucket(moment: datetime) -> _Bucket:
    return (moment.year, moment.month)


_PERIODS: tuple[tuple[str, Callable[[datetime], _Bucket]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names and
    :class:`RetentionSafetyError` if the computed plan would prune a pinned or
    latest-N protected artifact.
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for period, bucket_of in _PERIODS:
        limit = getattr(policy, period)
        seen: set[_Bucket] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(period)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a protected artifact."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    violations = sorted(protected & plan.prune_names)
    if violations:
        raise RetentionSafetyError(
            f"plan would prune protected artifacts: {', '.join(violations)}"
        )
    if plan.keep_names & plan.prune_names:
        raise RetentionSafetyError("artifact appears in both keep and prune sets")
