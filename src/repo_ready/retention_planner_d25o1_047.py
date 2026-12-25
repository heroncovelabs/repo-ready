"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

Artifacts are bucketed by UTC hour, day, ISO week and month.  For each
granularity the newest artifact in each of the newest ``N`` distinct buckets
is kept, where ``N`` is the configured count for that granularity.  On top of
the schedule two safety rules always apply, even when every count is zero:

* pinned artifacts are never pruned, and
* the newest ``keep_latest`` artifacts are never pruned.

Everything else is marked for pruning and its size is summed into
``reclaimed_bytes``.  :func:`verify_plan` re-checks that no pinned or
protected artifact ended up in the prune set; :func:`plan_retention` calls it
before returning so a broken plan can never be handed to a deleter.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a timezone-aware timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of hourly/daily/weekly/monthly buckets to keep plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes or duplicate
    names.  Artifacts with identical timestamps are ordered by name so the
    plan is deterministic.
    """
    ordered = _validated_newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for label, key_of in _BUCKETS:
        limit = getattr(policy, label)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = key_of(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact is marked for pruning."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RuntimeError(f"protected artifact marked for deletion: {artifact.name}")


def _validated_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    names: set[str] = set()
    items = list(artifacts)
    for artifact in items:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        names.add(artifact.name)
    return sorted(items, key=lambda artifact: (artifact.created_at, artifact.name), reverse=True)
