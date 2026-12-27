"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each
granularity (hourly, daily, weekly, monthly) the newest artifact in each of
the most recent ``N`` non-empty buckets is kept, where ``N`` is the configured
count.  Buckets are computed in UTC: hours and days by calendar, weeks by ISO
week, months by calendar month.

Two safety rules override the counts, even when all of them are zero:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts are always kept (the safety floor).

Every plan is checked by ``verify_plan`` before it is returned, so a pinned or
protected artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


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
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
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


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` in UTC; naive datetimes are rejected as ambiguous."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("artifact timestamps must be timezone-aware")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has an invalid size")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Both result tuples are ordered newest first.  ``reasons`` maps each kept
    artifact name to the rules that retained it.
    """
    items = list(artifacts)
    _validate(items)
    ordered = sorted(items, key=lambda a: (to_utc(a.created_at), a.name), reverse=True)

    reasons: dict[str, list[str]] = {}
    protected: set[str] = set()

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
            protected.add(artifact.name)
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
        protected.add(artifact.name)

    for rule, bucket_of in _BUCKETS:
        limit = getattr(policy, rule)
        seen_buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(seen_buckets) >= limit:
                break
            bucket = bucket_of(to_utc(artifact.created_at))
            if bucket not in seen_buckets:
                seen_buckets.add(bucket)
                reasons.setdefault(artifact.name, []).append(rule)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        protected=frozenset(protected),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` would delete a guarded artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")
        if artifact.name in kept:
            raise RetentionSafetyError(f"artifact {artifact.name!r} is both kept and pruned")
