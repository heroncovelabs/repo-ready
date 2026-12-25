"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into *keep* and *prune* sets according to a
:class:`RetentionPolicy` with hourly, daily, weekly and monthly counts.  For
each granularity the artifacts are walked newest first and the newest artifact
of each distinct UTC bucket is kept until that many buckets are covered:

- hourly: calendar hour, e.g. ``2026-03-01T14``;
- daily: calendar date;
- weekly: ISO year and week (weeks start on Monday);
- monthly: calendar year and month.

Two safety rules apply regardless of the counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so that the same instant always lands in the same bucket.  The
finished plan is checked with :func:`verify_plan`, which raises
:class:`RetentionSafetyError` if a pinned or protected artifact were ever
marked for deletion.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use an aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size {self.size_bytes}")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many hourly, daily, weekly and monthly buckets to keep."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps the name
    of every kept artifact to the rules that kept it (``pinned``, ``latest``,
    ``hourly``, ``daily``, ``weekly``, ``monthly``).  ``protected`` holds the
    names covered by the pin or safety-floor rules.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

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


def _select_buckets(
    ordered: list[Artifact], count: int, key: Callable[[datetime], Hashable]
) -> list[str]:
    """Return names of the newest artifact in each of the ``count`` newest buckets."""
    selected: list[str] = []
    seen: set[Hashable] = set()
    for artifact in ordered:
        if len(seen) >= count:
            break
        bucket = key(artifact.created_utc)
        if bucket not in seen:
            seen.add(bucket)
            selected.append(artifact.name)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    counts = Counter(artifact.name for artifact in items)
    duplicates = sorted(name for name, seen in counts.items() if seen > 1)
    if duplicates:
        raise ValueError(f"duplicate artifact names: {', '.join(duplicates)}")

    # Newest first; the name breaks ties so identical input yields identical plans.
    ordered = sorted(items, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_utc, reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact.name, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact.name, "latest")
    protected = frozenset(reasons)

    for reason, key in _GRANULARITIES:
        for name in _select_buckets(ordered, getattr(policy, reason), key):
            mark(name, reason)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` prunes a pinned or protected artifact."""
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in plan.protected)
    if unsafe:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {', '.join(unsafe)}")
    overlap = sorted({a.name for a in plan.keep} & {a.name for a in plan.prune})
    if overlap:
        raise RetentionSafetyError(f"artifacts both kept and pruned: {', '.join(overlap)}")
