"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune``
set using grandfather-father-son buckets evaluated in UTC:

- ``hourly``: the newest artifact in each of the ``hourly`` most recent
  distinct UTC hours that contain artifacts;
- ``daily``, ``weekly``, ``monthly``: the same idea on UTC calendar days,
  ISO weeks (Monday-based) and calendar months.

On top of the buckets, two protections always apply, even when every bucket
count is zero:

- artifacts explicitly marked ``pinned`` are kept;
- the ``latest_floor`` newest artifacts overall are kept.

``RetentionPlan.reclaimed_bytes`` is the total size of the prune set, and
``verify_plan`` re-checks that no pinned or floor-protected artifact was marked
for deletion.  Timestamps must be timezone-aware; naive datetimes are rejected
rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionError(ValueError):
    """Raised for invalid artifacts, policies, or plans."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC for bucketing.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor (all non-negative)."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_floor: int = 1

    def __post_init__(self) -> None:
        for label, value in (
            ("hourly", self.hourly),
            ("daily", self.daily),
            ("weekly", self.weekly),
            ("monthly", self.monthly),
            ("latest_floor", self.latest_floor),
        ):
            if value < 0:
                raise RetentionError(f"{label} must be >= 0, got {value}")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: names to keep and names to prune, newest first."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    kept_bytes: int
    protected: frozenset[str] = field(default_factory=frozenset)


def _bucket_keys(granularity: str, moment: datetime) -> object:
    if granularity == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if granularity == "daily":
        return (moment.year, moment.month, moment.day)
    if granularity == "weekly":
        iso = moment.isocalendar()
        return (iso[0], iso[1])
    if granularity == "monthly":
        return (moment.year, moment.month)
    raise RetentionError(f"unknown granularity {granularity!r}")


def _gfs_keeps(ordered: list[Artifact], granularity: str, count: int) -> set[str]:
    """Newest artifact in each of the ``count`` most recent distinct buckets.

    ``ordered`` must be sorted newest first, so the first artifact seen for a
    bucket is that bucket's newest.
    """
    if count <= 0:
        return set()
    chosen: set[str] = set()
    seen_buckets: list[object] = []
    for artifact in ordered:
        key = _bucket_keys(granularity, artifact.created_at.astimezone(timezone.utc))
        if key in seen_buckets:
            continue
        seen_buckets.append(key)
        chosen.add(artifact.name)
        if len(seen_buckets) >= count:
            break
    return chosen


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    # Newest first; ties broken by name so output is deterministic.
    ordered = sorted(
        artifacts,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )

    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.latest_floor])

    keep = set(protected)
    keep |= _gfs_keeps(ordered, "hourly", policy.hourly)
    keep |= _gfs_keeps(ordered, "daily", policy.daily)
    keep |= _gfs_keeps(ordered, "weekly", policy.weekly)
    keep |= _gfs_keeps(ordered, "monthly", policy.monthly)

    kept = tuple(a.name for a in ordered if a.name in keep)
    pruned = tuple(a.name for a in ordered if a.name not in keep)
    sizes = {a.name: a.size_bytes for a in ordered}
    plan = RetentionPlan(
        keep=kept,
        prune=pruned,
        reclaimed_bytes=sum(sizes[n] for n in pruned),
        kept_bytes=sum(sizes[n] for n in kept),
        protected=frozenset(protected),
    )
    verify_plan(plan, artifacts)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: list[Artifact] | tuple[Artifact, ...]) -> None:
    """Raise ``RetentionError`` if the plan deletes a protected artifact or is inconsistent."""
    by_name = {a.name: a for a in artifacts}
    if set(plan.keep) | set(plan.prune) != set(by_name) or set(plan.keep) & set(plan.prune):
        raise RetentionError("plan does not partition the artifacts")
    for name in plan.prune:
        artifact = by_name[name]
        if artifact.pinned or name in plan.protected:
            raise RetentionError(f"protected artifact {name!r} marked for deletion")
    expected = sum(by_name[n].size_bytes for n in plan.prune)
    if plan.reclaimed_bytes != expected:
        raise RetentionError("reclaimed_bytes does not match pruned artifacts")
