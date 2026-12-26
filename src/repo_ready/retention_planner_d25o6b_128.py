"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into *keep* and *prune* sets.  A
:class:`RetentionPolicy` sets how many hourly, daily, weekly and monthly
buckets to retain; for each granularity the newest artifact in each of the
most recent ``count`` non-empty buckets is kept.  Buckets are computed in UTC:

- hourly: calendar hour (``YYYY-MM-DD HH``);
- daily: calendar date;
- weekly: ISO week (Monday through Sunday);
- monthly: calendar month.

Two safety rules apply regardless of the bucket counts, even when all of them
are zero:

- pinned artifacts are always kept;
- the newest ``keep_latest`` artifacts form a safety floor and are always kept.

Every plan is verified before it is returned so that no pinned or protected
artifact is ever marked for deletion, and it reports the bytes reclaimed by
pruning.  Timestamps must be timezone-aware; naive datetimes are rejected
because their bucket would depend on the host's local time zone.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size {self.size_bytes}")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to retain per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field_name)
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative, got {value}")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each kept
    artifact name to the rules that retained it (``pinned``, ``latest``,
    ``hourly``, ``daily``, ``weekly``, ``monthly``).  ``protected`` holds the
    names covered by the safety rules (pinned or within the latest-N floor).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _bucket_winners(
    newest_first: list[Artifact], key: Callable[[datetime], Hashable], count: int
) -> list[Artifact]:
    """Return the newest artifact of each of the ``count`` most recent buckets."""
    winners: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in newest_first:
        if len(winners) >= count:
            break
        bucket = key(artifact.created_utc)
        if bucket not in seen:
            seen.add(bucket)
            winners.append(artifact)
    return winners


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    unsafe = sorted(
        artifact.name for artifact in plan.prune if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise ValueError(f"plan prunes pinned or protected artifacts: {', '.join(unsafe)}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    name_counts = Counter(artifact.name for artifact in items)
    duplicates = sorted(name for name, seen in name_counts.items() if seen > 1)
    if duplicates:
        raise ValueError(f"duplicate artifact names: {', '.join(duplicates)}")

    newest_first = sorted(items, key=lambda a: (a.created_utc, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in newest_first:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in newest_first[: policy.keep_latest]:
        mark(artifact, "latest")
    protected = frozenset(reasons)

    for label, key in _GRANULARITIES:
        for artifact in _bucket_winners(newest_first, key, getattr(policy, label)):
            mark(artifact, label)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan
