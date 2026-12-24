"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each of the
hourly, daily, weekly (ISO week) and monthly tiers, artifacts are grouped into
UTC calendar buckets and the newest artifact of each of the ``N`` most recent
buckets is kept, where ``N`` is the tier's configured count.

Two protections apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts form a safety floor and are always kept.

Every kept artifact records why it was kept.  The plan reports the bytes
reclaimed by pruning, and ``verify_plan`` (run automatically before a plan is
returned) guarantees that no pinned or protected artifact is marked for
deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

PINNED = "pinned"
LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a timezone-aware timestamp."""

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
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for tier in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, tier) < 0:
                raise ValueError(f"{tier} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``; artifacts are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected(self) -> frozenset[str]:
        """Names kept by a pin or the safety floor rather than by a tier."""
        return frozenset(
            name for name, why in self.reasons.items() if PINNED in why or LATEST in why
        )


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _newest_per_bucket(
    ordered: list[Artifact], bucket_of: Callable[[datetime], Hashable], count: int
) -> list[Artifact]:
    """Return the newest artifact from each of the ``count`` most recent buckets."""
    selected: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in ordered:
        if len(selected) >= count:
            break
        bucket = bucket_of(artifact.created_utc)
        if bucket not in seen:
            seen.add(bucket)
            selected.append(artifact)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, PINNED)
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, LATEST)
    for tier, bucket_of in _TIERS:
        for artifact in _newest_per_bucket(ordered, bucket_of, getattr(policy, tier)):
            mark(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy) -> None:
    """Raise ``AssertionError`` if ``plan`` would delete a pinned or protected artifact."""
    ordered = sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    doomed = protected & {a.name for a in plan.prune}
    if doomed:
        raise AssertionError(f"plan prunes protected artifacts: {sorted(doomed)}")
    if {a.name for a in plan.keep} & {a.name for a in plan.prune}:
        raise AssertionError("an artifact is both kept and pruned")
