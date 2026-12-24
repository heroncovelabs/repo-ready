"""GFS retention planner: decide which build artifacts to keep or prune.

Artifacts are classified with a grandfather-father-son scheme.  For each
granularity (hourly, daily, weekly, monthly) the newest artifact in each of
the most recent ``N`` distinct buckets is kept.  Buckets are computed in UTC:
hours and days by calendar, weeks by ISO week, months by calendar month.

Two safety rules always win over the bucket counts, even when every count is
zero: pinned artifacts are never pruned, and the newest ``keep_latest``
artifacts form a safety floor.  :func:`verify_plan` re-checks these rules and
:func:`plan_retention` runs it before returning, so a plan that would delete a
protected artifact is never handed to the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must not be empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be non-negative")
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
        for name in (*_BUCKETS, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention policy {name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total bytes freed by deleting every artifact in ``prune``."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    ``reasons`` maps each kept artifact name to why it is retained
    (``pinned``, ``latest``, or a granularity name).  Raises ``ValueError``
    on duplicate artifact names.
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
    for granularity, bucket_of in _BUCKETS.items():
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons.setdefault(artifact.name, []).append(granularity)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise ``ValueError`` if ``plan`` prunes a pinned or safety-floor artifact."""
    everything = sorted(
        (*plan.keep, *plan.prune), key=lambda a: (a.created_at, a.name), reverse=True
    )
    protected = {a.name for a in everything if a.pinned}
    protected.update(a.name for a in everything[: policy.keep_latest])
    violations = sorted(a.name for a in plan.prune if a.name in protected)
    if violations:
        raise ValueError(f"plan prunes protected artifacts: {', '.join(violations)}")
