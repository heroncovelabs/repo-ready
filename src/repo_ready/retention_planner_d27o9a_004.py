"""Plan which timestamped build artifacts to keep under GFS-style retention.

``plan_retention`` splits artifacts into a keep set and a prune set using
grandfather-father-son buckets (hourly, daily, weekly, monthly), computed in
UTC.  Each bucket kind keeps the newest artifact of each of its most recent N
buckets that contain artifacts.  Two protections always override the counts:

- artifacts marked ``pinned``;
- the ``min_latest`` newest artifacts overall (a safety floor, which applies
  even when every retention count is zero).

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  The plan reports reclaimed bytes for the prune set and
``verify_plan`` asserts that no protected artifact is marked for deletion.
Nothing is deleted by this module.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionError",
    "plan_retention",
    "verify_plan",
]


class RetentionError(ValueError):
    """Raised for invalid artifacts, policies, or a plan that violates protection."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact. ``created_at`` must be timezone-aware."""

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
    """How many buckets of each kind to keep, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise RetentionError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: names to keep and prune, with reclaimed bytes."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    protected: tuple[str, ...] = field(default=())


def _utc(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc)


def _hour_key(ts: datetime) -> tuple[int, ...]:
    u = _utc(ts)
    return (u.year, u.month, u.day, u.hour)


def _day_key(ts: datetime) -> tuple[int, ...]:
    u = _utc(ts)
    return (u.year, u.month, u.day)


def _week_key(ts: datetime) -> tuple[int, ...]:
    iso = _utc(ts).isocalendar()
    return (iso.year, iso.week)


def _month_key(ts: datetime) -> tuple[int, ...]:
    u = _utc(ts)
    return (u.year, u.month)


_BUCKETERS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _newest_per_bucket(
    artifacts: Iterable[Artifact],
    key: Callable[[datetime], tuple[int, ...]],
    count: int,
) -> set[str]:
    """Names of the newest artifact in each of the ``count`` most recent buckets."""
    if count == 0:
        return set()
    newest: dict[tuple[int, ...], Artifact] = {}
    for art in artifacts:
        k = key(art.created_at)
        best = newest.get(k)
        if best is None or (art.created_at, art.name) > (best.created_at, best.name):
            newest[k] = art
    recent = sorted(newest, reverse=True)[:count]
    return {newest[k].name for k in recent}


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    *,
    sizes: Mapping[str, int] | None = None,
) -> RetentionPlan:
    """Classify artifacts into keep and prune sets under ``policy``.

    ``sizes`` is an optional override mapping artifact name to byte size; it
    takes precedence over ``Artifact.size_bytes`` when present.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise RetentionError("duplicate artifact names")

    keep: set[str] = set()
    protected: set[str] = set()

    for art in items:
        if art.pinned:
            protected.add(art.name)

    by_recency = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
    protected.update(a.name for a in by_recency[: policy.min_latest])

    keep |= protected
    for attr, key in _BUCKETERS:
        keep |= _newest_per_bucket(items, key, getattr(policy, attr))

    prune_names = [a.name for a in items if a.name not in keep]
    prune_set = set(prune_names)
    sizes_map = sizes or {}
    reclaimed = sum(
        sizes_map.get(a.name, a.size_bytes) for a in items if a.name in prune_set
    )

    plan = RetentionPlan(
        keep=tuple(sorted(keep)),
        prune=tuple(sorted(prune_names)),
        reclaimed_bytes=reclaimed,
        protected=tuple(sorted(protected)),
    )
    verify_plan(plan, items)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Raise ``RetentionError`` if any pinned or protected artifact is pruned."""
    prune = set(plan.prune)
    for art in artifacts:
        if art.pinned and art.name in prune:
            raise RetentionError(f"pinned artifact {art.name!r} marked for deletion")
    bad = prune & set(plan.protected)
    if bad:
        raise RetentionError(f"protected artifacts marked for deletion: {sorted(bad)}")
