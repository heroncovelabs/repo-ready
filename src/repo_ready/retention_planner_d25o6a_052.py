"""GFS (hourly/daily/weekly/monthly) retention planning for timestamped artifacts.

``plan_retention`` classifies build artifacts into a ``keep`` and a ``prune``
set.  Each artifact is first bucketed by its UTC creation time:

- hourly: ``(year, month, day, hour)``;
- daily: UTC calendar date;
- weekly: ISO ``(year, week)``;
- monthly: ``(year, month)``.

For each granularity the newest unpinned artifact in each of the most recent
``N`` buckets is kept.  Pinned artifacts are always kept and do not consume
bucket slots.  Independently, the newest ``min_latest`` artifacts (pinned or
not) are always kept as a safety floor, even when every count is zero.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected rather than guessed at.  ``RetentionPlan.reclaimed_bytes``
is the total size of the prune set, and ``verify_plan`` re-checks that no
pinned or floor-protected artifact is marked for deletion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is stored normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and to prune, newest first."""

    keep: tuple[Artifact, ...] = ()
    prune: tuple[Artifact, ...] = ()
    protected: frozenset[str] = field(default_factory=frozenset)
    floor: frozenset[str] = field(default_factory=frozenset)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _bucket_keys(created: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = created.isocalendar()
    return {
        "hourly": (created.year, created.month, created.day, created.hour),
        "daily": (created.year, created.month, created.day),
        "weekly": (iso_year, iso_week),
        "monthly": (created.year, created.month),
    }


def _select_buckets(
    candidates: list[Artifact], granularity: str, count: int
) -> set[str]:
    """Return names of the newest artifact in each of the ``count`` newest buckets.

    ``candidates`` must be sorted newest first.
    """
    selected: set[str] = set()
    if count == 0:
        return selected
    seen: list[tuple[int, ...]] = []
    for artifact in candidates:
        key = _bucket_keys(artifact.created_at)[granularity]
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.append(key)
        selected.add(artifact.name)
    return selected


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Artifact names must be unique.  Ties on timestamp are broken by name so the
    result is deterministic.  Returned sequences are ordered newest first.
    """
    policy = policy or RetentionPolicy()
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)

    protected: set[str] = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.min_latest])

    unpinned = [a for a in ordered if not a.pinned]
    for granularity, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        protected |= _select_buckets(unpinned, granularity, count)

    keep = tuple(a for a in ordered if a.name in protected)
    prune = tuple(a for a in ordered if a.name not in protected)
    floor = frozenset(a.name for a in ordered[: policy.min_latest])
    return RetentionPlan(
        keep=keep,
        prune=prune,
        protected=frozenset(protected),
        floor=floor,
    )


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if the plan is inconsistent or prunes a protected artifact.

    Checks that keep and prune partition the planned artifacts, that no pinned
    artifact and no safety-floor artifact is in the prune set, and that the
    ``protected`` names are exactly the kept names.
    """
    keep_names = {a.name for a in plan.keep}
    prune_names = {a.name for a in plan.prune}
    if keep_names & prune_names:
        raise ValueError("artifact both kept and pruned")
    if keep_names != set(plan.protected):
        raise ValueError("protected set does not match kept artifacts")
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.floor:
            raise ValueError(f"safety-floor artifact {artifact.name!r} marked for deletion")
