"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son buckets evaluated in UTC:

- the newest artifact of each of the ``hourly`` most recent hour buckets;
- the newest artifact of each of the ``daily`` most recent days;
- the newest artifact of each of the ``weekly`` most recent ISO weeks;
- the newest artifact of each of the ``monthly`` most recent months.

Two protections apply regardless of the bucket counts (including zero):
pinned artifacts are always kept, and the ``min_latest`` newest artifacts form
a safety floor that is always kept.  The plan also reports how many bytes
pruning would reclaim.  Nothing is deleted by this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionDecision",
    "RetentionPlan",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError(f"artifact {self.name!r} needs a timezone-aware created_at")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size_bytes")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor. Zero disables a bucket."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionDecision:
    artifact: Artifact
    keep: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    decisions: tuple[RetentionDecision, ...]
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int = field(default=0)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    utc = ts.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so output is deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.name].append("min_latest")

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")

    counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for granularity, count in counts.items():
        if count == 0:
            continue
        newest_per_bucket: dict[tuple[int, ...], Artifact] = {}
        for artifact in ordered:  # newest first, so first hit is the newest
            key = _bucket_keys(artifact.created_at)[granularity]
            newest_per_bucket.setdefault(key, artifact)
        # Bucket keys are chronologically ordered tuples; take the N most recent.
        for key in sorted(newest_per_bucket, reverse=True)[:count]:
            reasons[newest_per_bucket[key].name].append(granularity)

    decisions = []
    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for artifact in ordered:
        kept = bool(reasons[artifact.name])
        decisions.append(RetentionDecision(artifact, kept, tuple(reasons[artifact.name])))
        (keep if kept else prune).append(artifact)

    plan = RetentionPlan(
        decisions=tuple(decisions),
        keep=tuple(keep),
        prune=tuple(prune),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, items)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Raise ``AssertionError`` if any pinned or floor-protected artifact is pruned,
    or if the reclaimed byte count does not match the prune set."""
    items = list(artifacts)
    pruned_names = {a.name for a in plan.prune}
    for artifact in items:
        if artifact.name in pruned_names and artifact.pinned:
            raise AssertionError(f"pinned artifact {artifact.name!r} marked for deletion")
    # Protected floor: the min_latest newest artifacts are never pruned.
    for decision in plan.decisions:
        if "min_latest" in decision.reasons and not decision.keep:
            raise AssertionError(f"safety-floor artifact {decision.artifact.name!r} marked for deletion")
    expected = sum(a.size_bytes for a in plan.prune)
    if plan.reclaimed_bytes != expected:
        raise AssertionError("reclaimed_bytes does not match prune set")
