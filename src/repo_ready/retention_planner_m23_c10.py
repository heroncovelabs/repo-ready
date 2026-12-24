"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Every artifact carries a timezone-aware timestamp, which is normalised to UTC
before bucketing so that the same instant always lands in the same bucket no
matter which offset it was recorded with.  Naive timestamps are rejected.

Artifacts are walked newest first (ties broken by name).  For each period the
newest artifact of each distinct bucket is kept until the configured number of
buckets has been filled:

* ``hourly``: UTC calendar hour.
* ``daily``: UTC calendar date.
* ``weekly``: ISO year and week (weeks start on Monday).
* ``monthly``: UTC calendar year and month.

On top of the GFS schedule two safety rules always apply, even when every
count is zero: pinned artifacts are never pruned, and the ``keep_latest``
newest artifacts form a safety floor.  Both are *protected*; :func:`verify_plan`
checks that no protected artifact ended up in the prune set and
:func:`plan_retention` runs that check before returning.

Only the Python standard library is used; results are deterministic.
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
    """A build artifact with a timezone-aware creation time and a size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per period plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep or prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return ts.astimezone(timezone.utc)


def _hour_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> Hashable:
    return ts.date()


def _week_key(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _month_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_PERIODS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has an invalid size")
        _utc(artifact)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    # Newest first; the stable pre-sort by name orders equal timestamps deterministically.
    items.sort(key=lambda a: a.name)
    items.sort(key=_utc, reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in items}
    for artifact in items:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in items[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for period, key_fn in _PERIODS:
        limit = getattr(policy, period)
        buckets: set[Hashable] = set()
        for artifact in items:
            if len(buckets) >= limit:
                break
            key = key_fn(_utc(artifact))
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in items if reasons[a.name]),
        prune=tuple(a for a in items if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {', '.join(unsafe)}")
