"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets.  For each granularity
(hourly, daily, weekly, monthly) the planner walks artifacts from newest to
oldest and keeps the newest artifact of each of the most recent ``N``
distinct UTC buckets, where ``N`` is the configured count.  Weekly buckets
are ISO weeks (Monday to Sunday); all bucketing happens in UTC so results do
not depend on the host time zone or on the offset an artifact was recorded in.

Two safety mechanisms override the counts, even when every count is zero:

* pinned artifacts are always kept;
* the ``keep_latest`` newest artifacts are always kept (the safety floor).

The finished plan is checked by :func:`verify_plan`, which raises
:class:`RetentionSafetyError` if a pinned or protected artifact were ever
marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_Bucketer = Callable[[datetime], Hashable]

_BUCKETERS: tuple[tuple[str, _Bucketer], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive created_at timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size_bytes")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names and
    :class:`RetentionSafetyError` if the resulting plan is unsafe.
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")

    for reason, bucketer in _BUCKETERS:
        limit = getattr(policy, reason)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucketer(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                mark(artifact, reason)

    protected = frozenset(
        artifact.name
        for artifact in ordered
        if {"pinned", "latest"} & set(reasons.get(artifact.name, ()))
    )
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a pinned or protected artifact."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {', '.join(unsafe)}")
    kept = {artifact.name for artifact in plan.keep}
    pruned = {artifact.name for artifact in plan.prune}
    if kept & pruned:
        raise RetentionSafetyError("artifacts appear in both keep and prune sets")
