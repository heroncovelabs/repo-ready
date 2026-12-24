"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

A :class:`RetentionPolicy` sets how many hourly, daily, weekly and monthly
buckets to retain.  Walking artifacts newest first, each tier keeps the newest
artifact of each of its ``N`` most recent distinct buckets; buckets are computed
in UTC (ISO weeks for the weekly tier), so timestamps from any timezone land in
the same bucket as their UTC instant.

Two safety rules override the counts: pinned artifacts are always kept, and the
``keep_latest`` newest artifacts form a floor that is kept even when every tier
count is zero.  :func:`plan_retention` returns a :class:`RetentionPlan` with
the keep and prune sets, the reasons each artifact is kept and the bytes the
prune set would reclaim.  :func:`verify_plan` re-checks that no pinned or
protected artifact is marked for deletion and raises
:class:`RetentionSafetyError` otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for malformed artifacts or policies."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} has a negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per GFS tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field) < 0:
                raise RetentionError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`.

    ``keep`` and ``prune`` are newest-first tuples of artifacts; ``reasons``
    maps each kept artifact name to the rules that kept it; ``protected``
    holds the names of pinned and latest-floor artifacts.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_TIERS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: tuple(ts.isocalendar()[:2])),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(
        artifacts, key=lambda a: (a.created_utc, a.name), reverse=True
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        remaining = getattr(policy, tier)
        last_bucket = None
        for artifact in ordered:
            if remaining == 0:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket != last_bucket:
                reasons[artifact.name].append(tier)
                last_bucket = bucket
                remaining -= 1

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` deletes a protected artifact."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(
            "plan would delete protected artifact(s): " + ", ".join(unsafe)
        )
    overlap = {a.name for a in plan.keep} & {a.name for a in plan.prune}
    if overlap:
        raise RetentionSafetyError(
            "artifact(s) in both keep and prune: " + ", ".join(sorted(overlap))
        )
