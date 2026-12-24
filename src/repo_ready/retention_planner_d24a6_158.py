"""GFS (grandfather-father-son) retention planner for build artifacts.

Artifacts are classified into *keep* and *prune* sets.  For each granularity
(hourly, daily, weekly, monthly) the newest artifact of each of the N most
recent populated buckets is kept, where N is the configured count.  Buckets
are computed in UTC: hours and days by calendar, weeks by ISO week (Monday
start), months by calendar month.

Two safety rules apply regardless of the counts, even when all are zero:

* pinned artifacts are always kept;
* the ``keep_latest`` newest artifacts are always kept (the safety floor).

:func:`plan_retention` verifies the resulting plan with :func:`verify_plan`
before returning it, so a pinned or protected artifact can never appear in the
prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: tuple(ts.isocalendar())[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"created_at of {self.name!r} must be timezone-aware")
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise ValueError(f"size_bytes of {self.name!r} must be a non-negative int")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*_BUCKET_KEYS, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names and
    :class:`RetentionSafetyError` if the plan fails verification.
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for granularity, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(granularity)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` would delete a protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.name in kept:
            raise RetentionSafetyError(f"{artifact.name!r} is both kept and pruned")
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")
