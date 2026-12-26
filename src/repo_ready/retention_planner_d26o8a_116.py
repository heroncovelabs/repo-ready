"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each
period (hourly, daily, weekly, monthly) the newest artifact of each of the
``N`` most recent non-empty buckets is kept, where ``N`` is the configured
count for that period.  Buckets are computed in UTC: hours and days are
calendar hours and days, weeks are ISO weeks (Monday start) and months are
calendar months.

Two safety rules apply regardless of the counts, even when all are zero:

* pinned artifacts are always kept;
* the ``keep_latest`` newest artifacts are always kept (the safety floor).

Pinned and floor artifacts are "protected".  ``verify_plan`` checks that no
protected artifact is marked for deletion, and ``plan_retention`` runs it
before returning, so a returned plan is guaranteed safe.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

PERIODS = ("hourly", "daily", "weekly", "monthly")
PINNED = "pinned"
SAFETY_FLOOR = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per period, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*PERIODS, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first.

    ``reasons`` maps each kept artifact name to the rules that retained it
    (period names, ``"pinned"`` or ``"latest"``).  ``protected`` holds the
    names of pinned and safety-floor artifacts.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


class UnsafePlanError(AssertionError):
    """Raised when a plan would delete a pinned or protected artifact."""


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": _hour_key,
    "daily": _day_key,
    "weekly": _week_key,
    "monthly": _month_key,
}


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        moment = artifact.created_at
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(f"created_at of {artifact.name!r} must be timezone-aware")
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise TypeError(f"size_bytes of {artifact.name!r} must be an int")
        if artifact.size_bytes < 0:
            raise ValueError(f"size_bytes of {artifact.name!r} must be non-negative")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for duplicate names, naive timestamps or negative
    sizes, and ``TypeError`` for non-integer sizes.
    """
    items = list(artifacts)
    _validate(items)
    # Newest first; ties broken by name so the result is deterministic.
    ordered = sorted(items, key=lambda a: a.name)
    ordered.sort(key=_utc, reverse=True)

    reasons: dict[str, list[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append(SAFETY_FLOOR)
    protected = frozenset(reasons)

    for period in PERIODS:
        limit = getattr(policy, period)
        bucket_key = _BUCKET_KEYS[period]
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                reasons.setdefault(artifact.name, []).append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``UnsafePlanError`` if ``plan`` would delete a protected artifact.

    An artifact counts as protected when it is pinned or listed in
    ``plan.protected``.  Artifacts that appear in both keep and prune are
    also rejected.
    """
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise UnsafePlanError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.protected:
            raise UnsafePlanError(f"protected artifact {artifact.name!r} marked for deletion")
        if artifact.name in kept:
            raise UnsafePlanError(f"artifact {artifact.name!r} is both kept and pruned")
