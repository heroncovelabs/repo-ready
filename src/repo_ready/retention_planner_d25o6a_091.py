"""Plan GFS-style retention for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
Grandfather-Father-Son buckets:

- ``hourly``: the newest artifact in each of the most recent N UTC hours;
- ``daily``: the newest artifact in each of the most recent N UTC days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks;
- ``monthly``: the newest artifact in each of the most recent N UTC months.

Independently of those counts, the newest ``min_latest`` artifacts are always
kept, and pinned artifacts are always kept, even when every count is zero.
Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
``reclaimed_bytes`` is the sum of sizes of the artifacts marked for pruning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor; all values must be >= 0."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: ``keep`` and ``prune`` partition the input artifacts."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str] = field(default_factory=frozenset)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _bucket_keys(moment: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        "hourly": (moment.year, moment.month, moment.day, moment.hour),
        "daily": (moment.year, moment.month, moment.day),
        "weekly": (iso_year, iso_week),
        "monthly": (moment.year, moment.month),
    }


def _gfs_keep_names(ordered: list[Artifact], policy: RetentionPolicy) -> set[str]:
    """``ordered`` is newest-first. Return names kept by the GFS bucket rules."""
    keep: set[str] = set()
    for granularity in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, granularity)
        if limit == 0:
            continue
        seen: dict[tuple[int, ...], str] = {}
        for artifact in ordered:  # newest first: first hit per bucket is its newest
            key = _bucket_keys(_utc(artifact))[granularity]
            if key not in seen:
                seen[key] = artifact.name
        # Buckets are visited newest-first because ``ordered`` is newest-first.
        for key in list(seen)[:limit]:
            keep.add(seen[key])
    return keep


def plan_retention(artifacts: list[Artifact] | tuple[Artifact, ...], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``."""
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks timestamp ties so results are deterministic.
    ordered = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)

    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.min_latest])
    keep_names = protected | _gfs_keep_names(ordered, policy)

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)
    plan = RetentionPlan(keep=keep, prune=prune, protected=frozenset(protected))
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if any pinned or protected artifact is pruned."""
    pruned_names = {a.name for a in plan.prune}
    bad = sorted((pruned_names & plan.protected) | {a.name for a in plan.prune if a.pinned})
    if bad:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {', '.join(bad)}")
    if {a.name for a in plan.keep} & pruned_names:
        raise RetentionSafetyError("an artifact is both kept and pruned")
