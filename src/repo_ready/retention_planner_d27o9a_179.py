"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  Every timestamp
must be timezone-aware; it is normalised to UTC before bucketing, so the same
instant always lands in the same bucket regardless of its original offset.

Each tier keeps the newest artifact of each of its most recent buckets:

- ``hourly``: one per UTC hour;
- ``daily``: one per UTC calendar day;
- ``weekly``: one per ISO week (Monday to Sunday, UTC);
- ``monthly``: one per UTC calendar month.

Two safety rules apply on top of the tiers and cannot be switched off by
setting every count to zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

``verify_plan`` independently re-checks a plan and raises
:class:`RetentionSafetyError` if a pinned or protected artifact would be
deleted; ``plan_retention`` runs it before returning.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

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
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must not be empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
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


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    return sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)


def _protected_names(ordered: list[Artifact], policy: RetentionPolicy) -> frozenset[str]:
    latest = {artifact.name for artifact in ordered[: policy.keep_latest]}
    pinned = {artifact.name for artifact in ordered if artifact.pinned}
    return frozenset(latest | pinned)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Both result tuples are ordered newest first.  ``reasons`` maps every kept
    artifact name to the rules that retained it.
    """
    ordered = _newest_first(artifacts)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def retain(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            retain(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        retain(artifact, "latest")

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                retain(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=_protected_names(ordered, policy),
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` deletes a protected artifact.

    Protection is recomputed from the plan's artifacts rather than trusted from
    ``plan.protected``, so a tampered or hand-built plan is still caught.
    """
    keep_names = {artifact.name for artifact in plan.keep}
    overlap = keep_names & {artifact.name for artifact in plan.prune}
    if overlap:
        raise RetentionSafetyError(f"artifacts both kept and pruned: {sorted(overlap)}")

    protected = _protected_names(_newest_first((*plan.keep, *plan.prune)), policy)
    violations = sorted(artifact.name for artifact in plan.prune if artifact.name in protected)
    if violations:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {violations}")
