"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets.  For each granularity
(hourly, daily, weekly, monthly) the newest artifact of each of the most
recent ``N`` occupied buckets is kept.  Buckets are computed in UTC: hours and
days by calendar, weeks by ISO-8601 week (Monday start), months by calendar.

Two safety rules apply regardless of the configured counts:

* pinned artifacts are never pruned;
* the newest ``keep_latest`` artifacts are always kept (the safety floor).

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact is never handed out.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

HOURLY = "hourly"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"
PINNED = "pinned"
LATEST = "latest"


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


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
        for field in (HOURLY, DAILY, WEEKLY, MONTHLY, "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _bucket_hour(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _bucket_day(moment: datetime) -> Hashable:
    return moment.date()


def _bucket_week(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _bucket_month(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (HOURLY, _bucket_hour),
    (DAILY, _bucket_day),
    (WEEKLY, _bucket_week),
    (MONTHLY, _bucket_month),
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
            raise ValueError(f"artifact {artifact.name!r} must have a non-negative integer size")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    stamps = {artifact.name: _utc(artifact) for artifact in items}
    newest_first = sorted(items, key=lambda a: (stamps[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in newest_first[: policy.keep_latest]:
        mark(artifact, LATEST)
    for artifact in newest_first:
        if artifact.pinned:
            mark(artifact, PINNED)
    protected = frozenset(reasons)

    for label, bucket_of in _BUCKETS:
        limit = getattr(policy, label)
        seen_buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(seen_buckets) >= limit:
                break
            bucket = bucket_of(stamps[artifact.name])
            if bucket not in seen_buckets:
                seen_buckets.add(bucket)
                mark(artifact, label)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a pinned or protected artifact."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"plan would delete protected artifact {artifact.name!r}")
