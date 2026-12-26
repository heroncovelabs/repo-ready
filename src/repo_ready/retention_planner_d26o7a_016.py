"""GFS (hourly/daily/weekly/monthly) retention planner for build artifacts.

Given timestamped artifacts, :func:`plan_retention` decides which ones to keep
and which to prune.  The policy is grandfather-father-son style:

* ``hourly``  - newest artifact in each of the most recent N UTC hours that
  contain artifacts;
* ``daily``   - newest artifact in each of the most recent N UTC calendar days;
* ``weekly``  - newest artifact in each of the most recent N ISO weeks
  (Monday-based, UTC);
* ``monthly`` - newest artifact in each of the most recent N UTC calendar
  months.

On top of that, two protections always apply and can never be overridden by
retention counts:

* artifacts marked ``pinned`` are always kept;
* the ``min_latest`` newest artifacts (the safety floor) are always kept, even
  when every retention count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing,
so bucket boundaries are always UTC boundaries.  Naive datetimes are rejected
rather than guessed at.  The plan reports reclaimed bytes (the sum of the sizes
of pruned artifacts) and an internal check guarantees that no pinned or
floor-protected artifact is ever listed for deletion.
"""

from __future__ import annotations

from collections.abc import Iterable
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
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    timestamp: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.timestamp, datetime):
            raise TypeError("artifact timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")
        # Normalise to UTC so all bucketing happens on UTC boundaries.
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per GFS tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 3

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: which artifacts to keep, which to prune, and why."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total bytes freed if every artifact in :attr:`prune` is deleted."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        """Total bytes of artifacts that are kept."""
        return sum(a.size_bytes for a in self.keep)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _select_tier(
    ordered: list[Artifact], tier: str, count: int, reasons: dict[str, list[str]]
) -> None:
    """Mark the newest artifact of each of the newest ``count`` buckets."""
    if count <= 0:
        return
    chosen_buckets: dict[tuple[int, ...], Artifact] = {}
    # ``ordered`` is newest first, so the first artifact seen per bucket is the
    # newest one in that bucket.
    for artifact in ordered:
        key = _bucket_keys(artifact.timestamp)[tier]
        if key not in chosen_buckets:
            if len(chosen_buckets) >= count:
                break
            chosen_buckets[key] = artifact
    for artifact in chosen_buckets.values():
        reasons[artifact.name].append(tier)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Artifact names must be unique.  Output tuples are ordered newest first.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)

    ordered = sorted(items, key=lambda a: (a.timestamp, a.name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for tier in ("hourly", "daily", "weekly", "monthly"):
        _select_tier(ordered, tier, getattr(policy, tier), reasons)

    floor_names = {a.name for a in ordered[: policy.min_latest]}
    for artifact in ordered:
        if artifact.name in floor_names:
            reasons[artifact.name].append("latest")
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])

    # Safety invariant: protected artifacts must never be marked for deletion.
    for artifact in prune:
        if artifact.pinned or artifact.name in floor_names:
            raise RuntimeError(
                f"internal error: protected artifact {artifact.name!r} marked for pruning"
            )

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(r) for name, r in reasons.items() if r},
    )
