"""Grandfather-father-son (GFS) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into *keep* and *prune* sets using a
:class:`RetentionPolicy` with hourly, daily, weekly and monthly counts.  Each
tier walks the artifacts from newest to oldest and keeps the newest artifact in
each of the most recent ``N`` distinct buckets that contain an artifact.
Buckets are computed in UTC: hours and days by calendar, weeks by ISO week
(Monday start), months by calendar month.

Two safety rules override the tiers: pinned artifacts are always kept, and the
newest ``keep_latest`` artifacts form a safety floor that is kept even when
every tier count is zero.  :func:`verify_plan` re-checks that no pinned or
protected artifact was marked for deletion, and :func:`plan_retention` runs it
before returning.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for invalid artifacts, policies, or unsafe plans."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a timezone-aware timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RetentionError("artifact name must be a non-empty string")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field_name) < 0:
                raise RetentionError(f"{field_name} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each kept
    artifact name to the rules that kept it, and ``protected`` holds the names
    covered by the safety rules (pinned or within the latest-N floor).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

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
    return (iso[0], iso[1])


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def _select_tier(
    ordered: tuple[Artifact, ...], count: int, bucket_of: Callable[[datetime], Hashable]
) -> list[str]:
    """Names of the newest artifact in each of the ``count`` newest buckets."""
    selected: list[str] = []
    seen: set[Hashable] = set()
    for artifact in ordered:
        if len(seen) >= count:
            break
        bucket = bucket_of(artifact.created_at_utc)
        if bucket not in seen:
            seen.add(bucket)
            selected.append(artifact.name)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = tuple(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    ordered = tuple(
        sorted(items, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    )
    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact.name, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact.name, "latest")
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        for name in _select_tier(ordered, getattr(policy, tier), bucket_of):
            mark(name, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionError` if a pinned or protected artifact is pruned."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionError(f"protected artifacts marked for deletion: {unsafe}")
    overlap = {a.name for a in plan.keep} & {a.name for a in plan.prune}
    if overlap:
        raise RetentionError(f"artifacts both kept and pruned: {sorted(overlap)}")
