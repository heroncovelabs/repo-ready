"""Plan GFS (hourly/daily/weekly/monthly) retention for build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set.  Nothing
is deleted: the result is only a plan.  An artifact is kept when any of these
protects it:

- it is pinned, through ``Artifact.pinned`` or the ``pins`` argument;
- it is one of the ``keep_latest`` newest artifacts (the safety floor);
- it is the newest artifact in one of the most recent ``hourly``, ``daily``,
  ``weekly`` or ``monthly`` buckets.

Buckets are calendar periods in UTC (weeks are ISO weeks, starting Monday).
Only buckets that contain an artifact count towards a tier, so the plan depends
on the inputs alone and never on the current time.  Pinned and floor artifacts
occupy their buckets like any other.  Artifacts with equal timestamps are
ranked by name, the lexicographically smallest counting as newest.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``name`` is its unique identity.

    ``created_at`` must be timezone-aware.  Any zone is accepted and is
    converted to UTC for ordering and bucketing.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("name must be a str")
        if not self.name:
            raise ValueError("name must not be empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        _check_count("size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise TypeError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each tier retains, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _check_count(field, getattr(self, field))


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, each ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    *,
    pins: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan.

    ``pins`` names extra artifacts to preserve; names that match no artifact
    are ignored.  Raises ``ValueError`` if two artifacts share a name and
    ``TypeError`` if ``pins`` is a single string.
    """
    ordered = _newest_first(artifacts)
    pinned = _pin_set(pins)
    protected = _protected_names(ordered, policy, pinned)
    prune = tuple(a for a in ordered if a.name not in protected)
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in protected),
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, ordered, policy, pins=pinned)
    return plan


def verify_plan(
    plan: RetentionPlan,
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    *,
    pins: Iterable[str] = (),
) -> None:
    """Check ``plan`` against the inventory before anything is deleted.

    Raises ``RetentionSafetyError`` if a pinned or protected artifact is marked
    for pruning, if keep and prune do not cover every artifact exactly once, or
    if ``reclaimed_bytes`` does not equal the total size of the prune set.
    """
    ordered = _newest_first(artifacts)
    pinned = _pin_set(pins)
    protected = _protected_names(ordered, policy, pinned)

    unsafe = sorted(
        a.name
        for a in plan.prune
        if a.pinned or a.name in pinned or a.name in protected
    )
    if unsafe:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {', '.join(unsafe)}"
        )
    planned = (*plan.keep, *plan.prune)
    by_name = {a.name: a for a in ordered}
    if (
        len(planned) != len(ordered)
        or len({a.name for a in planned}) != len(planned)
        or any(by_name.get(a.name) != a for a in planned)
    ):
        raise RetentionSafetyError("plan does not match the artifact inventory")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _check_count(field: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int")
    if value < 0:
        raise ValueError(f"{field} must not be negative")


def _pin_set(pins: Iterable[str]) -> frozenset[str]:
    # A bare string would be split into characters and silently protect nothing.
    if isinstance(pins, str):
        raise TypeError("pins must be an iterable of names, not a str")
    return frozenset(pins)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    by_name = sorted(artifacts, key=lambda a: a.name)
    for first, second in zip(by_name, by_name[1:]):
        if first.name == second.name:
            raise ValueError(f"duplicate artifact name: {first.name}")
    # The sort is stable, so equal timestamps stay in name order.
    return sorted(by_name, key=_utc, reverse=True)


def _hour(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


def _protected_names(
    ordered: list[Artifact], policy: RetentionPolicy, pins: frozenset[str]
) -> set[str]:
    """Names that must be kept, given artifacts ordered newest first."""
    protected = {a.name for a in ordered if a.pinned or a.name in pins}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    tiers: tuple[tuple[int, Callable[[datetime], Hashable]], ...] = (
        (policy.hourly, _hour),
        (policy.daily, _day),
        (policy.weekly, _week),
        (policy.monthly, _month),
    )
    for count, bucket_of in tiers:
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in seen:
                seen.add(bucket)
                protected.add(artifact.name)
    return protected
