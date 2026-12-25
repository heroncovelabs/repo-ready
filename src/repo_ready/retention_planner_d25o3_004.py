"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets.  Each tier (hourly,
daily, weekly, monthly) keeps the newest artifact of each of its ``N`` most
recent non-empty UTC buckets:

* hourly  -- calendar hour ``(year, month, day, hour)``
* daily   -- calendar day ``(year, month, day)``
* weekly  -- ISO week ``(iso_year, iso_week)``, weeks start on Monday
* monthly -- calendar month ``(year, month)``

Two safety rules apply regardless of the tier counts, even when all of them
are zero: pinned artifacts are always kept, and the newest ``keep_latest``
artifacts form a safety floor that is always kept.  Both are *protected*, and
:func:`verify_plan` checks that no protected artifact is ever pruned.

All timestamps must be timezone-aware; they are normalized to UTC before
bucketing so the same instant always lands in the same bucket.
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

PROTECTED_REASONS = frozenset({REASON_PINNED, REASON_LATEST})


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a UTC creation time."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each tier keeps, plus the latest-N safety floor."""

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
    """Result of :func:`plan_retention`; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, frozenset[str]] = field(default_factory=dict)

    @property
    def protected(self) -> frozenset[str]:
        """Names of artifacts kept because they are pinned or in the safety floor."""
        return frozenset(
            name for name, reasons in self.reasons.items() if reasons & PROTECTED_REASONS
        )

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        """Total size of the artifacts that are kept."""
        return sum(artifact.size_bytes for artifact in self.keep)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    (REASON_DAILY, lambda ts: (ts.year, ts.month, ts.day)),
    (REASON_WEEKLY, lambda ts: tuple(ts.isocalendar())[:2]),
    (REASON_MONTHLY, lambda ts: (ts.year, ts.month)),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names.
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, set[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, set()).add(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, set()).add(REASON_LATEST)

    for reason, bucket_of in _TIERS:
        limit = getattr(policy, reason)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons.setdefault(artifact.name, set()).add(reason)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: frozenset(tags) for name, tags in reasons.items()},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` deletes anything protected."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionSafetyError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")
        if artifact.name in kept:
            raise RetentionSafetyError(f"artifact {artifact.name!r} is both kept and pruned")
