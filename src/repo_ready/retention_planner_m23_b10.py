"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune``
set using grandfather-father-son rules:

- ``hourly``: newest artifact in each of the most recent ``hourly`` distinct
  UTC hours that contain artifacts;
- ``daily``, ``weekly`` (ISO weeks), and ``monthly`` analogues.

Artifacts are protected and always kept when they are pinned, or when they
are among the newest ``min_latest`` artifacts.  Those protections hold even
when every GFS count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps raise ``ValueError``.  Artifact names must be unique.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise ValueError(f"artifact {self.name!r}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(
                f"artifact {self.name!r}: created_at must be timezone-aware"
            )
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """GFS bucket counts and the latest-N safety floor.

    Every count must be a non-negative int.  A count of zero disables that
    bucket class; it does not remove the pinned or latest-N protections.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: ``keep`` and ``prune`` are sorted newest first."""

    keep: tuple[Artifact, ...] = ()
    prune: tuple[Artifact, ...] = ()

    @property
    def reclaimed_bytes(self) -> int:
        """Total size in bytes of artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, ...]:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _month_key(ts: datetime) -> tuple[int, ...]:
    return (ts.year, ts.month)


def _select_buckets(
    newest_first: Iterable[Artifact],
    count: int,
    key: Callable[[datetime], tuple[int, ...]],
) -> set[str]:
    """Return names of the newest artifact in each of the ``count`` newest buckets."""
    selected: set[str] = set()
    if count <= 0:
        return selected
    seen: set[tuple[int, ...]] = set()
    for artifact in newest_first:
        bucket = key(artifact.created_at)
        if bucket in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(bucket)
        selected.add(artifact.name)
    return selected


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    An artifact is kept if it is pinned, is among the newest
    ``policy.min_latest`` artifacts, or is selected by any GFS bucket rule.
    Everything else is marked for pruning.
    """
    if not isinstance(policy, RetentionPolicy):
        raise ValueError("policy must be a RetentionPolicy")

    items = list(artifacts)
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise ValueError("artifacts must be Artifact instances")
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Sort newest first in UTC; name breaks ties deterministically.
    # Bucket keys are computed from the UTC view of each timestamp.
    ordered = sorted(
        items,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )
    utc_view = [
        Artifact(
            name=a.name,
            created_at=a.created_at.astimezone(timezone.utc),
            size_bytes=a.size_bytes,
            pinned=a.pinned,
        )
        for a in ordered
    ]

    keep_names: set[str] = {a.name for a in ordered if a.pinned}
    keep_names.update(a.name for a in ordered[: policy.min_latest])
    keep_names.update(_select_buckets(utc_view, policy.hourly, _hour_key))
    keep_names.update(_select_buckets(utc_view, policy.daily, _day_key))
    keep_names.update(_select_buckets(utc_view, policy.weekly, _week_key))
    keep_names.update(_select_buckets(utc_view, policy.monthly, _month_key))

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)

    # Invariant check: a pinned artifact must never be marked for deletion.
    if any(a.pinned for a in prune):
        raise RuntimeError("internal error: pinned artifact selected for pruning")

    return RetentionPlan(keep=keep, prune=prune)
