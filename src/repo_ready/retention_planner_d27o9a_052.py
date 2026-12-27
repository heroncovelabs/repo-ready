"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so artifacts produced in different zones are compared fairly.

An artifact is kept when any of the following holds:

- it is ``pinned``;
- it is among the ``keep_latest`` newest artifacts (the safety floor);
- it is the newest artifact of one of the ``hourly`` most recent UTC hours,
  ``daily`` most recent UTC days, ``weekly`` most recent ISO weeks or
  ``monthly`` most recent UTC months that contain artifacts.

Everything else is pruned.  The plan reports the bytes reclaimed by pruning and
is verified before it is returned so a pinned or safety-floor artifact can
never end up in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly/daily/weekly/monthly buckets to keep, plus a safety floor."""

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
    """Result of :func:`plan_retention`; ``reasons`` maps kept names to why."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected_names(self) -> frozenset[str]:
        return frozenset(
            name
            for name, reasons in self.reasons.items()
            if REASON_PINNED in reasons or REASON_LATEST in reasons
        )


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


def _to_utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size_bytes")


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact is marked for pruning."""
    protected = plan.protected_names
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise RuntimeError(f"protected artifact {artifact.name!r} marked for deletion")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(
        ((_to_utc(artifact), artifact) for artifact in artifacts),
        key=lambda pair: (-pair[0].timestamp(), pair[1].name),
    )

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for index, (_, artifact) in enumerate(ordered):
        if artifact.pinned:
            mark(artifact, REASON_PINNED)
        if index < policy.keep_latest:
            mark(artifact, REASON_LATEST)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for moment, artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(moment)
            if key not in buckets:
                buckets.add(key)
                mark(artifact, tier)

    keep = tuple(artifact for _, artifact in ordered if artifact.name in reasons)
    prune = tuple(artifact for _, artifact in ordered if artifact.name not in reasons)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(values) for name, values in reasons.items()},
    )
    verify_plan(plan)
    return plan
