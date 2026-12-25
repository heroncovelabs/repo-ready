"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each artifact carries a timezone-aware creation timestamp, a size in bytes and
an optional ``pinned`` flag.  :func:`plan_retention` splits artifacts into a
keep set and a prune set according to a :class:`RetentionPolicy`:

* timestamps are normalized to UTC and grouped into hourly, daily, ISO-weekly
  and monthly buckets;
* for each tier the newest artifact of each of the ``N`` most recent buckets
  is kept, where ``N`` is the tier's configured count;
* pinned artifacts and the ``keep_latest`` newest artifacts are *protected*
  and always kept, even when every tier count is zero.

The resulting :class:`RetentionPlan` reports why each artifact is kept, the
bytes reclaimed by pruning, and is verified so that no protected artifact is
ever marked for deletion.  Ordering ties are broken by artifact name, so the
plan depends only on the artifacts, never on input order.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique name."""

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
            raise ValueError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


@dataclass(frozen=True)
class RetentionPlan:
    """Artifacts to keep and prune, newest first, with keep reasons."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected_names(self) -> frozenset[str]:
        return frozenset(
            name
            for name, why in self.reasons.items()
            if PINNED in why or LATEST in why
        )

    def verify(self) -> None:
        """Raise ``ValueError`` if a pinned or protected artifact is pruned."""
        protected = self.protected_names
        for artifact in self.prune:
            if artifact.pinned or artifact.name in protected:
                raise ValueError(f"protected artifact {artifact.name!r} marked for deletion")

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [artifact.name for artifact in self.keep],
            "prune": [artifact.name for artifact in self.prune],
            "reasons": {name: list(why) for name, why in self.reasons.items()},
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    plan.verify()
    return plan
