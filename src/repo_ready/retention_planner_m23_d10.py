"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Pure standard library.  :func:`planRetention` takes a list of
:class:`Artifact` records and a :class:`RetentionPolicy` and returns a
:class:`RetentionPlan` splitting the artifacts into ``keep`` and ``prune``.

An artifact is kept when at least one rule claims it:

``pinned``
    The artifact is explicitly pinned (``Artifact.pinned``).
``latest``
    It is one of the ``keep_latest`` newest artifacts (the safety floor).
``hourly`` / ``daily`` / ``weekly`` / ``monthly``
    It is the newest artifact of one of the ``N`` most recent UTC hours,
    days, ISO weeks or calendar months that contain an artifact, where ``N``
    is the matching policy count.

Pinned artifacts and the safety floor are honoured even when every GFS count
is zero.  Timestamps must be timezone-aware; they are converted to UTC before
bucketing, so the same instant always lands in the same bucket whatever its
original offset.  Ties on timestamp are broken by name, which makes the plan
depend only on its inputs.

Before returning, the plan is checked so that no pinned or protected artifact
appears in ``prune``; a violation raises :class:`RetentionSafetyError`.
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
    "planRetention",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact: unique name, creation time, size and pin flag."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`planRetention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps every
    kept artifact name to the rules that claimed it, and ``protected`` holds
    the names of pinned and safety-floor artifacts.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hourBucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _dayBucket(moment: datetime) -> Hashable:
    return moment.date()


def _weekBucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _monthBucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GFS_RULES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hourBucket),
    ("daily", _dayBucket),
    ("weekly", _weekBucket),
    ("monthly", _monthBucket),
)


def _toUtc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use an aware datetime")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size_bytes")


def _verifyPlan(prune: Iterable[Artifact], protected: frozenset[str]) -> None:
    for artifact in prune:
        if artifact.pinned or artifact.name in protected:
            raise RetentionSafetyError(f"plan would delete protected artifact {artifact.name!r}")


def planRetention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    utc = {artifact.name: _toUtc(artifact) for artifact in items}
    newestFirst = sorted(items, key=lambda a: (utc[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def claim(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in newestFirst:
        if artifact.pinned:
            claim(artifact, "pinned")
    for artifact in newestFirst[: policy.keep_latest]:
        claim(artifact, "latest")
    protected = frozenset(reasons)

    for rule, bucketOf in _GFS_RULES:
        limit = getattr(policy, rule)
        buckets: set[Hashable] = set()
        for artifact in newestFirst:
            if len(buckets) >= limit:
                break
            bucket = bucketOf(utc[artifact.name])
            if bucket not in buckets:
                buckets.add(bucket)
                claim(artifact, rule)

    keep = tuple(a for a in newestFirst if a.name in reasons)
    prune = tuple(a for a in newestFirst if a.name not in reasons)
    _verifyPlan(prune, protected)
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
