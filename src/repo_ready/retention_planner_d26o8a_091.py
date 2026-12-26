"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each :class:`Artifact` carries a unique name, a timezone-aware creation time,
its size in bytes and an optional ``pinned`` flag.  :func:`plan_retention`
splits a collection of artifacts into keep and prune sets according to a
:class:`RetentionPolicy`:

* For each of the hourly, daily, weekly (ISO week) and monthly rules, the
  newest artifact of each of the ``N`` most recent non-empty buckets is kept.
  Buckets are computed on the UTC timestamp, so the same instant always lands
  in the same bucket whatever offset it was recorded with.
* The ``keep_latest`` newest artifacts are protected as a safety floor, even
  when every rule count is zero.
* Pinned artifacts are always kept.

The resulting :class:`RetentionPlan` reports why each artifact is kept, how
many bytes pruning reclaims, and is checked by :func:`verify_plan` so that no
pinned or protected artifact is ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

BucketKey = tuple[int, ...]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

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

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly/daily/weekly/monthly buckets to keep, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets (newest first) with keep reasons and reclaimed bytes."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [artifact.name for artifact in self.keep],
            "prune": [artifact.name for artifact in self.prune],
            "reasons": {name: list(why) for name, why in self.reasons.items()},
            "protected": sorted(self.protected),
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def _hour_key(moment: datetime) -> BucketKey:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> BucketKey:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> BucketKey:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> BucketKey:
    return (moment.year, moment.month)


_RULES: tuple[tuple[str, Callable[[datetime], BucketKey]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    protected: set[str] = set()

    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
        protected.add(artifact.name)
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
            protected.add(artifact.name)

    for rule, bucket_of in _RULES:
        limit = getattr(policy, rule)
        seen: set[BucketKey] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(rule)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"artifact {artifact.name!r} is pinned or protected but marked for deletion"
            )
