"""GFS-style retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set using
Grandfather-Father-Son buckets:

- ``hourly``: the newest artifact in each of the most recent N UTC hours;
- ``daily``: the newest artifact in each of the most recent N UTC days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks
  (weeks start on Monday);
- ``monthly``: the newest artifact in each of the most recent N UTC months.

On top of those counts two protections always apply, even when every count is
zero:

- every artifact named in ``pinned`` is kept;
- the ``min_latest`` most recent artifacts are kept as a safety floor.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing,
so the same instant expressed with different offsets lands in the same bucket.
Naive datetimes are rejected rather than guessed at.

The planner performs no filesystem access. ``reclaimed_bytes`` is the sum of
``size_bytes`` for the prune set, and the plan is checked before it is
returned so that no pinned or protected artifact can appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionSafetyError",
    "plan_retention",
]


class RetentionSafetyError(RuntimeError):
    """Raised if a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``, created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")

    @property
    def utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, and the latest-N floor."""

    hourly: int = 24
    daily: int = 7
    weekly: int = 4
    monthly: int = 12
    min_latest: int = 3

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: ``keep`` and ``prune`` are artifact names, newest first.

    ``reasons`` maps each kept name to the rules that protect it, such as
    ``"hourly"``, ``"daily"``, ``"weekly"``, ``"monthly"``, ``"latest"`` or
    ``"pinned"``.
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _bucket_keys(utc: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy | None = None,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so output is deterministic.
    ordered = sorted(items, key=lambda a: (a.utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def protect(name: str, reason: str) -> None:
        reasons.setdefault(name, [])
        if reason not in reasons[name]:
            reasons[name].append(reason)

    pinned_set = set(pinned)
    for a in ordered:
        if a.name in pinned_set:
            protect(a.name, "pinned")

    for a in ordered[: policy.min_latest]:
        protect(a.name, "latest")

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
        for a in ordered:  # newest first, so first hit is the bucket's newest
            key = _bucket_keys(a.utc)[granularity]
            newest_per_bucket.setdefault(key, a)
        for key in sorted(newest_per_bucket, reverse=True)[:count]:
            protect(newest_per_bucket[key].name, granularity)

    keep = tuple(a.name for a in ordered if a.name in reasons)
    prune_items = [a for a in ordered if a.name not in reasons]
    prune = tuple(a.name for a in prune_items)
    reclaimed = sum(a.size_bytes for a in prune_items)

    floor = {a.name for a in ordered[: policy.min_latest]}
    _check_safety(prune, pinned_set, floor)

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed,
        reasons={name: tuple(rs) for name, rs in reasons.items()},
    )


def _check_safety(prune: tuple[str, ...], pinned: set[str], floor: set[str]) -> None:
    doomed = (pinned | floor).intersection(prune)
    if doomed:
        raise RetentionSafetyError(f"pinned or protected artifacts marked for deletion: {sorted(doomed)}")
