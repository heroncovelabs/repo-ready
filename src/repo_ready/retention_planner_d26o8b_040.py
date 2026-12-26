"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- each tier (``hourly``, ``daily``, ``weekly``, ``monthly``) keeps the newest
  artifact of each of its ``N`` most recent non-empty buckets.  Buckets are
  computed in UTC: calendar hour, calendar day, ISO week and calendar month;
- the ``keep_latest`` newest artifacts are always kept as a safety floor, even
  when every tier count is zero;
- pinned artifacts are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so artifacts recorded in different offsets are compared correctly.
The resulting :class:`RetentionPlan` reports the bytes reclaimed by pruning and
is checked with :func:`verify_plan` before it is returned, so a pinned or
protected artifact can never be marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(UTC)


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per GFS tier plus a latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`, artifacts ordered newest first.

    ``reasons`` maps each kept artifact name to the rules that kept it and
    ``protected`` names the artifacts covered by the safety floor or a pin.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def _select_buckets(
    newest_first: list[Artifact],
    bucket_of: Callable[[datetime], Hashable],
    count: int,
) -> list[Artifact]:
    """Return the newest artifact of each of the ``count`` newest buckets."""
    selected: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in newest_first:
        if len(selected) >= count:
            break
        bucket = bucket_of(artifact.created_at_utc)
        if bucket not in seen:
            seen.add(bucket)
            selected.append(artifact)
    return selected


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if the plan prunes a guarded artifact."""
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionSafetyError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    newest_first = sorted(items, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(selected: Iterable[Artifact], reason: str) -> None:
        for artifact in selected:
            reasons.setdefault(artifact.name, []).append(reason)

    latest = newest_first[: policy.keep_latest]
    pinned = [artifact for artifact in newest_first if artifact.pinned]
    mark(latest, "latest")
    mark(pinned, "pinned")
    for tier, bucket_of in _TIERS:
        mark(_select_buckets(newest_first, bucket_of, getattr(policy, tier)), tier)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=frozenset(a.name for a in latest + pinned),
    )
    verify_plan(plan)
    return plan
