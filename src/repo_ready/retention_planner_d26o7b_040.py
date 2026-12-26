"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son style rules evaluated in UTC:

- ``hourly``: the newest artifact in each of the most recent N UTC clock hours;
- ``daily``: the newest artifact in each of the most recent N UTC calendar days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks
  (weeks start on Monday);
- ``monthly``: the newest artifact in each of the most recent N UTC months.

Buckets are counted from the newest artifact backwards, so an artifact is
kept only if it is the newest in its bucket and that bucket is within the
configured count.

Independently of those counts, the following are always kept:

- every artifact marked ``pinned``;
- the newest ``latest_n`` artifacts (the safety floor), even when every count
  is zero.

``RetentionPlan.reclaimed_bytes`` is the total size of the artifacts marked
for pruning. Before returning, the planner verifies that no pinned or
protected artifact is in the prune set and raises ``RuntimeError`` otherwise.

Naive datetimes are rejected rather than guessed at, so bucket membership is
never dependent on the host's local timezone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: ``keep`` and ``prune`` are ordered newest first.

    ``protected`` lists artifacts kept by the pin or latest-N floor rules.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: tuple[Artifact, ...]
    reclaimed_bytes: int = field(default=0)


def _bucket_keys(moment: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        "hourly": (moment.year, moment.month, moment.day, moment.hour),
        "daily": (moment.year, moment.month, moment.day),
        "weekly": (iso_year, iso_week),
        "monthly": (moment.year, moment.month),
    }


def _select_by_granularity(
    ordered: list[Artifact], granularity: str, count: int
) -> set[str]:
    """Return names of the newest artifact in each of the newest ``count`` buckets."""
    selected: set[str] = set()
    if count <= 0:
        return selected
    seen_buckets: list[tuple[int, ...]] = []
    seen_set: set[tuple[int, ...]] = set()
    for artifact in ordered:
        key = _bucket_keys(artifact.created_at)[granularity]
        if key in seen_set:
            continue
        if len(seen_buckets) >= count:
            break
        seen_set.add(key)
        seen_buckets.append(key)
        selected.add(artifact.name)
    return selected


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so the result is deterministic.
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)

    pinned = {a.name for a in ordered if a.pinned}
    floor = {a.name for a in ordered[: policy.latest_n]}
    protected = pinned | floor

    gfs: set[str] = set()
    for granularity in ("hourly", "daily", "weekly", "monthly"):
        gfs |= _select_by_granularity(ordered, granularity, getattr(policy, granularity))

    kept_names = protected | gfs
    keep = tuple(a for a in ordered if a.name in kept_names)
    prune = tuple(a for a in ordered if a.name not in kept_names)
    protected_tuple = tuple(a for a in ordered if a.name in protected)

    # Invariant check: protected artifacts must never be marked for deletion.
    if any(a.name in protected or a.pinned for a in prune):
        raise RuntimeError("retention planner attempted to prune a protected artifact")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        protected=protected_tuple,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
