"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` sorts artifacts newest first and keeps, for each period of
the :class:`RetentionPolicy`, the newest artifact in each of the most recent
``hourly``/``daily``/``weekly``/``monthly`` buckets.  Buckets are computed in
UTC: hours and days by calendar, weeks by ISO week, months by calendar month.

Two safety rules apply regardless of the counts, even when all are zero:

- pinned artifacts are always kept;
- the newest ``keep_latest`` artifacts are always kept (the safety floor).

Everything else is pruned.  The resulting :class:`RetentionPlan` reports the
bytes reclaimed by pruning and is checked by :func:`verify_plan`, which raises
if any pinned or protected artifact was marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per period, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, newest first, with the reasons each kept item survives."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    protected: set[str] = set()
    for index, artifact in enumerate(ordered):
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
            protected.add(artifact.name)
        if index < policy.keep_latest:
            reasons[artifact.name].append("latest")
            protected.add(artifact.name)

    for period, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact is set for deletion."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise RuntimeError(f"protected artifacts marked for deletion: {', '.join(unsafe)}")
