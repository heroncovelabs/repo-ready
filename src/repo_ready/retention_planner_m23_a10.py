"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` splits artifacts into a ``keep`` and a ``prune`` set using
grandfather-father-son buckets evaluated in UTC:

- ``hourly``: the newest artifact in each of the newest ``hourly`` UTC hours;
- ``daily``: the newest artifact in each of the newest ``daily`` UTC days;
- ``weekly``: the newest artifact in each of the newest ``weekly`` ISO weeks;
- ``monthly``: the newest artifact in each of the newest ``monthly`` months.

Independently of the counts, pinned artifacts and the ``latest_n`` newest
artifacts are always kept (the safety floor).  Timestamps must be timezone-aware;
naive datetimes raise ``ValueError``.  Results are deterministic: artifacts are
ordered newest first with the name as a tie-breaker.
"""

from __future__ import annotations

from collections.abc import Callable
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
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of hourly/daily/weekly/monthly buckets and the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: kept and pruned artifacts, newest first."""

    keep: tuple[Artifact, ...] = field(default_factory=tuple)
    prune: tuple[Artifact, ...] = field(default_factory=tuple)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> tuple[int, int, int, int]:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> tuple[int, int, int]:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> tuple[int, int]:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> tuple[int, int]:
    return (moment.year, moment.month)


def _select_buckets(
    ordered: list[Artifact],
    count: int,
    key_of: Callable[[datetime], object],
    selected: set[str],
) -> None:
    """Add the newest artifact of each of the newest ``count`` buckets."""
    if count == 0:
        return
    seen: set[object] = set()
    for artifact in ordered:
        key = key_of(artifact.created_at.astimezone(timezone.utc))
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(key)
        selected.add(artifact.name)


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Pinned artifacts and the ``policy.latest_n`` newest artifacts are always
    kept, even when every retention count is zero.  Duplicate artifact names
    raise ``ValueError``.
    """
    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(
        artifacts,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )

    selected: set[str] = {artifact.name for artifact in ordered if artifact.pinned}
    selected.update(artifact.name for artifact in ordered[: policy.latest_n])

    _select_buckets(ordered, policy.hourly, _hour_key, selected)
    _select_buckets(ordered, policy.daily, _day_key, selected)
    _select_buckets(ordered, policy.weekly, _week_key, selected)
    _select_buckets(ordered, policy.monthly, _month_key, selected)

    keep = tuple(a for a in ordered if a.name in selected)
    prune = tuple(a for a in ordered if a.name not in selected)

    if any(a.pinned for a in prune):
        raise RuntimeError("internal error: pinned artifact marked for pruning")
    return RetentionPlan(keep=keep, prune=prune)
