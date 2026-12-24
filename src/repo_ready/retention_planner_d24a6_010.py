"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into keep and prune sets.  Each tier of a
:class:`RetentionPolicy` (hourly, daily, weekly, monthly) keeps the newest
artifact of each of its N most recent non-empty buckets.  Buckets are computed
on UTC-normalized timestamps: hours, calendar days, ISO weeks (Monday start)
and calendar months.

Two safety rules apply regardless of the tier counts, even when all are zero:
pinned artifacts are always kept, and the ``keep_latest`` newest artifacts
form a safety floor that is never pruned.  The finished plan is checked by
:func:`verify_plan`, which raises :class:`RetentionSafetyError` if a pinned or
protected artifact ever appears in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for malformed artifacts or policies."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RetentionError("artifact name must be a non-empty string")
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
    """Outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each
    kept artifact name to the rules that retained it, and ``protected`` holds
    the names covered by the pin or safety-floor rules.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def retain(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            retain(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        retain(artifact, "latest")
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket not in seen:
                seen.add(bucket)
                retain(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise RetentionSafetyError(f"plan would prune protected artifacts: {', '.join(unsafe)}")
