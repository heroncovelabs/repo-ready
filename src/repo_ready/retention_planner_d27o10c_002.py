"""Plan which timestamped build artifacts to keep or prune (GFS retention).

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son style buckets evaluated in UTC:

- ``hourly``: the newest artifact in each of the most recent N distinct UTC hours;
- ``daily``: the newest artifact in each of the most recent N distinct UTC days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks;
- ``monthly``: the newest artifact in each of the most recent N UTC months.

Two protections are applied on top of the buckets and can never be overridden:

- artifacts marked ``pinned`` are always kept;
- the ``min_latest`` newest artifacts are always kept (safety floor), even when
  every bucket count is zero.

The planner never touches the filesystem; it only reports what would be pruned
and how many bytes that reclaims.  Naive datetimes are rejected rather than
guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionError",
    "plan_retention",
    "verify_plan",
]


class RetentionError(ValueError):
    """Raised for invalid artifacts, policies, or plans."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC for bucketing.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"artifact {self.name!r} size must be an int")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} size must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor (all non-negative ints)."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted artifact names."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    protected: tuple[str, ...]
    reclaimed_bytes: int


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _bucket_keep(ordered: list[Artifact], granularity: str, count: int) -> set[str]:
    """Keep the newest artifact of each of the ``count`` newest buckets.

    ``ordered`` must be sorted newest first, so the first artifact seen in a
    bucket is that bucket's newest.
    """
    kept: set[str] = set()
    if count == 0:
        return kept
    seen_buckets: dict[tuple[int, ...], None] = {}
    for artifact in ordered:
        key = _bucket_keys(_utc(artifact.created_at))[granularity]
        if key in seen_buckets:
            continue
        if len(seen_buckets) >= count:
            break
        seen_buckets[key] = None
        kept.add(artifact.name)
    return kept


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    protected: set[str] = {a.name for a in items if a.pinned}
    protected.update(a.name for a in ordered[: policy.min_latest])

    keep: set[str] = set(protected)
    for granularity in ("hourly", "daily", "weekly", "monthly"):
        keep |= _bucket_keep(ordered, granularity, getattr(policy, granularity))

    prune = sorted(n for n in names if n not in keep)
    sizes = {a.name: a.size_bytes for a in items}
    return RetentionPlan(
        keep=tuple(sorted(keep)),
        prune=tuple(prune),
        protected=tuple(sorted(protected)),
        reclaimed_bytes=sum(sizes[n] for n in prune),
    )


def verify_plan(artifacts: list[Artifact] | tuple[Artifact, ...], plan: RetentionPlan) -> None:
    """Raise ``RetentionError`` if any pinned or protected artifact is marked for pruning.

    Also checks that keep and prune partition the artifact names and that the
    reclaimed byte count matches the pruned sizes.
    """
    pruned = set(plan.prune)
    pinned = {a.name for a in artifacts if a.pinned}
    unsafe = sorted((pinned | set(plan.protected)) & pruned)
    if unsafe:
        raise RetentionError(f"protected artifacts marked for pruning: {unsafe}")
    all_names = {a.name for a in artifacts}
    if set(plan.keep) | pruned != all_names or set(plan.keep) & pruned:
        raise RetentionError("plan keep/prune sets do not partition the artifacts")
    sizes = {a.name: a.size_bytes for a in artifacts}
    if sum(sizes[n] for n in plan.prune) != plan.reclaimed_bytes:
        raise RetentionError("reclaimed_bytes does not match pruned artifact sizes")
