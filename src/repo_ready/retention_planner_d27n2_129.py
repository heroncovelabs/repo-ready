"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Pure standard library.  :func:`plan_retention` takes an iterable of
:class:`Artifact` records and a :class:`RetentionPolicy` and returns a
:class:`RetentionPlan` splitting the artifacts into ``keep`` and ``prune``.

Timestamps must be timezone-aware; they are converted to UTC before they are
bucketed, so artifacts recorded in different offsets compare correctly.  Each
GFS tier walks the artifacts newest first and keeps the newest artifact of
each distinct bucket until it has kept ``count`` buckets:

``hourly``
    UTC calendar hour (``2026-12-28T14``).
``daily``
    UTC calendar date.
``weekly``
    ISO 8601 week (Monday to Sunday, UTC).
``monthly``
    UTC calendar month.

Two safety rules override the tiers, even when every count is zero: pinned
artifacts are always kept, and so are the ``keep_latest`` newest artifacts.
Before the plan is returned it is checked that no pinned or protected
artifact was marked for pruning; a violation raises
:class:`RetentionSafetyError` rather than producing an unsafe plan.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Iterable
from datetime import datetime, timezone

__all__ = [
    "TIERS",
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
]

PINNED = "pinned"
LATEST = "latest"


def _hour(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day(moment: datetime) -> Hashable:
    return moment.date()


def _week(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


#: GFS tiers in evaluation order, each with its UTC bucket-key function.
TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour),
    ("daily", _day),
    ("weekly", _week),
    ("monthly", _month),
)


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would prune a pinned or protected artifact."""


@dataclasses.dataclass(frozen=True)
class Artifact:
    """A build artifact: unique ``name``, aware ``created_at``, size in bytes."""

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
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclasses.dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each tier keeps, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            if getattr(self, field.name) < 0:
                raise ValueError(f"{field.name} must not be negative")


@dataclasses.dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`, artifacts ordered newest first.

    ``reasons`` maps each kept artifact's name to the rules that kept it
    (``"pinned"``, ``"latest"`` or a tier name).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(
        artifacts, key=lambda artifact: (artifact.created_utc, artifact.name), reverse=True
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for tier, bucket_of in TIERS:
        count = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    keep = tuple(artifact for artifact in ordered if reasons[artifact.name])
    prune = tuple(artifact for artifact in ordered if not reasons[artifact.name])
    _verify_safety(prune, ordered[: policy.keep_latest])
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )


def _verify_safety(
    prune: tuple[Artifact, ...], protected: list[Artifact]
) -> None:
    protected_names = {artifact.name for artifact in protected}
    for artifact in prune:
        if artifact.pinned or artifact.name in protected_names:
            raise RetentionSafetyError(
                f"refusing to prune protected artifact {artifact.name!r}"
            )
