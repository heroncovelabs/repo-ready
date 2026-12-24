"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each artifact carries a timezone-aware creation timestamp, a size in bytes and
an optional ``pinned`` flag.  A :class:`RetentionPolicy` states how many
hourly, daily, weekly and monthly buckets to retain plus a ``keep_latest``
safety floor.  :func:`plan_retention` splits the artifacts into keep and prune
sets:

* timestamps are normalised to UTC before bucketing, so the same instant always
  lands in the same bucket regardless of the offset it was recorded with;
* for every period the newest artifact of each distinct bucket is kept, newest
  bucket first, until the configured count of buckets is reached (hourly
  buckets are UTC clock hours, daily buckets UTC dates, weekly buckets ISO
  weeks starting Monday and monthly buckets calendar months);
* pinned artifacts and the ``keep_latest`` newest artifacts are always kept,
  even when every period count is zero.

The finished plan is verified before it is returned: if a pinned or protected
artifact ever ended up in the prune set, :class:`RetentionSafetyError` is
raised instead of handing back a destructive plan.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact eligible for retention planning."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per period plus the latest-N safety floor."""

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
    """Outcome of :func:`plan_retention`; artifact tuples are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_Bucket = Callable[[datetime], Hashable]

_PERIODS: tuple[tuple[str, _Bucket], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for period, bucket_of in _PERIODS:
        limit: int = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={a.name: tuple(reasons[a.name]) for a in ordered if reasons[a.name]},
    )
    _verify(plan, protected={a.name for a in ordered if a.pinned} | set(names[: policy.keep_latest]))
    return plan


def _verify(plan: RetentionPlan, protected: set[str]) -> None:
    doomed = sorted(protected.intersection(a.name for a in plan.prune))
    if doomed:
        raise RetentionSafetyError(f"plan would prune protected artifacts: {', '.join(doomed)}")
