"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into keep and prune sets.  For each
period (hourly, daily, weekly, monthly) the newest artifact of each of the
``N`` most recent populated UTC buckets is kept, where ``N`` is the configured
count for that period.  Weekly buckets use ISO weeks (Monday start).

Two safety rules always apply, even when every period count is zero:

* artifacts flagged ``pinned`` are never pruned;
* the ``keep_latest`` newest artifacts are never pruned.

Timestamps must be timezone-aware; they are normalized to UTC before bucketing
so the same instant expressed in different offsets lands in the same bucket.
The finished plan is checked by ``verify_plan`` before it is returned, so a
plan that would delete a pinned or protected artifact is never handed out.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"

_PROTECTED_REASONS = frozenset({REASON_PINNED, REASON_LATEST})

_BUCKET_KEYS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    (REASON_DAILY, lambda ts: ts.date()),
    (REASON_WEEKLY, lambda ts: ts.isocalendar()[:2]),
    (REASON_MONTHLY, lambda ts: (ts.year, ts.month)),
)


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would prune a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Per-period bucket counts plus the ``keep_latest`` safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected(self) -> frozenset[str]:
        """Names kept because they are pinned or within the latest-N floor."""
        return frozenset(
            name
            for name, reasons in self.reasons.items()
            if _PROTECTED_REASONS.intersection(reasons)
        )


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(
        artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for period, bucket_key in _BUCKET_KEYS:
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` prunes a protected artifact.

    Protection is recomputed from the artifacts themselves rather than trusted
    from ``plan.reasons``: pinned artifacts and the ``keep_latest`` newest
    artifacts across keep and prune must all be in the keep set.
    """
    everything = sorted(
        plan.keep + plan.prune, key=lambda a: (a.created_at_utc, a.name), reverse=True
    )
    required = {a.name for a in everything if a.pinned}
    required.update(a.name for a in everything[: policy.keep_latest])
    violations = sorted(required.intersection(a.name for a in plan.prune))
    if violations:
        raise RetentionSafetyError(
            f"plan prunes protected artifacts: {', '.join(violations)}"
        )
