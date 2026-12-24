"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` keep the newest artifact of
  each of the most recent N distinct UTC hours, days, ISO weeks and months that
  contain at least one artifact;
- ``keep_latest`` is a safety floor that always keeps the newest N artifacts;
- pinned artifacts are always kept, whatever the policy says.

All timestamps must be timezone-aware and are bucketed in UTC, so the same
instant always lands in the same bucket regardless of its original offset.
The resulting :class:`RetentionPlan` reports why each artifact is kept and how
many bytes pruning would reclaim.  Before returning, the plan is verified so
that no pinned or safety-floor artifact is ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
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
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


# Bucket key functions per GFS tier, evaluated on UTC timestamps.
_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {size!r}")


def _verify(plan: RetentionPlan, protected: set[str]) -> None:
    violations = sorted(a.name for a in plan.prune if a.pinned or a.name in protected)
    if violations:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {violations}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Return the keep/prune plan for ``artifacts`` under ``policy``."""
    items = list(artifacts)
    _validate(items)
    newest_first = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in newest_first}
    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    protected = {a.name for a in newest_first[: policy.keep_latest]}
    for name in protected:
        reasons[name].append("latest")

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if reasons[a.name]),
        prune=tuple(a for a in newest_first if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    _verify(plan, protected)
    return plan
