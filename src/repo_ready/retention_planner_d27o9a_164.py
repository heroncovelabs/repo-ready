"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into keep and prune sets:

- for each of the hourly, daily, weekly (ISO week) and monthly tiers, the
  newest artifact in each of the ``N`` most recent non-empty buckets is kept;
- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept as a safety floor, even
  when every tier count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant always lands in the same bucket.  Every plan is
verified before it is returned: if a pinned or protected artifact would be
pruned, :class:`RetentionSafetyError` is raised instead.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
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
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use an aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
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
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_BucketKey = Callable[[datetime], tuple[int, ...]]

_TIERS: tuple[tuple[str, _BucketKey], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: tuple(ts.isocalendar()[:2])),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _select_buckets(ordered: Sequence[Artifact], key: _BucketKey, count: int) -> list[str]:
    """Return the newest artifact name from each of the ``count`` newest buckets."""
    selected: list[str] = []
    seen: set[tuple[int, ...]] = set()
    for artifact in ordered:
        if len(seen) >= count:
            break
        bucket = key(_utc(artifact))
        if bucket not in seen:
            seen.add(bucket)
            selected.append(artifact.name)
    return selected


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {', '.join(unsafe)}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(items, key=lambda a: a.name)
    ordered.sort(key=_utc, reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact.name, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact.name, "latest")
    for tier, key in _TIERS:
        for name in _select_buckets(ordered, key, getattr(policy, tier)):
            mark(name, tier)

    protected = frozenset(name for name, why in reasons.items() if {"pinned", "latest"} & set(why))
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan
