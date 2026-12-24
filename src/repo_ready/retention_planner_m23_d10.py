"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Pure standard library.  :func:`plan_retention` takes a sequence of
:class:`Artifact` records and a :class:`RetentionPolicy` and returns a
:class:`RetentionPlan` splitting the artifacts into ``keep`` and ``prune``.

Timestamps must be timezone-aware; they are converted to UTC before being
bucketed, so the same instant always lands in the same bucket whatever offset
it was recorded with.  The buckets are:

``hourly``
    UTC calendar hour (``2024-03-01T13``).
``daily``
    UTC calendar date.
``weekly``
    ISO 8601 week (Monday to Sunday, UTC).
``monthly``
    UTC calendar month.

For each rule the newest artifact of each of the newest ``N`` distinct
buckets is kept, as in restic or borg.  On top of the rules two safety
mechanisms always apply, even when every count is zero:

* artifacts with ``pinned=True`` are never pruned;
* the ``keep_latest`` newest artifacts (the safety floor) are never pruned.

Before returning, the plan is checked so that no pinned or protected artifact
is in ``prune``; a violation raises :class:`RetentionSafetyError`.
``reclaimed_bytes`` is the total size of the pruned artifacts.  Both lists are
ordered newest first (ties broken by name), so the plan depends only on the
input contents.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
]


class RetentionSafetyError(RuntimeError):
    """A plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact: unique name, creation time, size and pin flag."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each period to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`.

    ``reasons`` maps every kept artifact name to why it is kept
    (``"pinned"``, ``"latest"``, ``"hourly"``, ``"daily"``, ``"weekly"``,
    ``"monthly"``); ``protected`` names the artifacts kept by a safety rule.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day(moment: datetime) -> Hashable:
    return moment.date()


def _week(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_RULES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour),
    ("daily", _day),
    ("weekly", _week),
    ("monthly", _month),
)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_utc, reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for rule, bucket_of in _RULES:
        limit = getattr(policy, rule)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(rule)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    unsafe = sorted(a.name for a in prune if a.pinned or a.name in protected)
    if unsafe:
        raise RetentionSafetyError(f"plan would prune protected artifacts: {unsafe}")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
