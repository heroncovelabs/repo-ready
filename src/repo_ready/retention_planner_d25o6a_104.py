"""Grandfather-father-son retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set using
configurable hourly, daily, weekly and monthly counts, all bucketed in UTC:

- hourly:  distinct UTC hours (``YYYY-MM-DD HH``);
- daily:   distinct UTC calendar dates;
- weekly:  distinct ISO weeks (Monday-start);
- monthly: distinct UTC calendar months.

For each tier the newest unpinned artifact of each of the most recent N
buckets is kept.  Independently of the tier counts, the ``latest_min`` newest
artifacts are always kept as a safety floor, and pinned artifacts are always
kept.  Pinned artifacts do not consume tier slots.

Every plan is self-checked before it is returned: no pinned or floor-protected
artifact may appear in the prune set.  ``RetentionPlan.reclaimed_bytes`` is the
sum of the sizes of the pruned artifacts.

Timestamps must be timezone-aware; aware values are normalised to UTC and
naive values are rejected rather than guessed at.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
]

_TIERS = ("hourly", "daily", "weekly", "monthly")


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
            raise TypeError(f"created_at for {self.name!r} must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"created_at for {self.name!r} must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"size_bytes for {self.name!r} must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to retain per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_min: int = 1

    def __post_init__(self) -> None:
        for field_name in (*_TIERS, "latest_min"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _hour_key(ts: datetime) -> tuple[int, int, int, int]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, int, int]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, int]:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


_KEY_FUNCS: dict[str, Callable[[datetime], tuple]] = {
    "hourly": _hour_key,
    "daily": _day_key,
    "weekly": _week_key,
    "monthly": _month_key,
}


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")

    for artifact in ordered[: policy.latest_min]:
        reasons[artifact.name].append("latest")

    candidates = [a for a in ordered if not a.pinned]
    for tier in _TIERS:
        limit = getattr(policy, tier)
        if limit == 0:
            continue
        key_of = _KEY_FUNCS[tier]
        seen: set[tuple] = set()
        for artifact in candidates:
            key = key_of(artifact.created_at)
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen.add(key)
            reasons[artifact.name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])

    _self_check(keep, prune, ordered, policy)

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(r) for name, r in reasons.items() if r},
    )


def _self_check(
    keep: tuple[Artifact, ...],
    prune: tuple[Artifact, ...],
    ordered: list[Artifact],
    policy: RetentionPolicy,
) -> None:
    """Fail loudly if any protected artifact would be marked for deletion."""
    pruned_names = {a.name for a in prune}
    protected = {a.name for a in ordered if a.pinned}
    protected |= {a.name for a in ordered[: policy.latest_min]}
    leaked = sorted(protected & pruned_names)
    if leaked:
        raise RuntimeError(f"retention plan would prune protected artifacts: {leaked}")
    if len(keep) + len(prune) != len(ordered):
        raise RuntimeError("retention plan lost or duplicated artifacts")
