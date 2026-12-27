"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Pure standard library.  :func:`plan_retention` takes the artifacts the caller
already listed and a :class:`RetentionPolicy`, and splits them into keep and
prune sets without touching any storage.

Rules
-----
- Timestamps must be timezone-aware; they are normalised to UTC before any
  bucketing, so the same instant always lands in the same bucket.
- For each granularity the newest artifact of each of the ``N`` most recent
  buckets is kept: hourly buckets are UTC clock hours, daily buckets UTC
  calendar days, weekly buckets ISO weeks (Monday start) and monthly buckets
  UTC calendar months.
- Pinned artifacts are always kept.
- The ``keep_latest`` newest artifacts are always kept as a safety floor,
  even when every GFS count is zero.

The finished plan is checked by :func:`verify_plan`, which raises
:class:`RetentionSafetyError` if a pinned or protected artifact would be
pruned.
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
    "verify_plan",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must not be empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, label) < 0:
                raise ValueError(f"{label} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    protected: set[str] = set()

    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
        protected.add(artifact.name)
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
            protected.add(artifact.name)

    for label, bucket_of in _BUCKETS.items():
        limit = getattr(policy, label)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if the plan prunes a guarded artifact."""
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionSafetyError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"protected artifact {artifact.name!r} marked for deletion"
            )
