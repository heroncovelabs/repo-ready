"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each of the
hourly, daily, weekly (ISO week) and monthly granularities the policy keeps the
newest artifact in each of the N most recent buckets that contain an artifact.
All bucketing happens in UTC, so timestamps must be timezone-aware.

Two safety rules apply regardless of the GFS counts, even when they are all
zero: pinned artifacts are always kept, and the newest ``keep_latest``
artifacts are always kept.  ``verify_plan`` re-checks that no pinned or
protected artifact ended up in the prune set; ``plan_retention`` calls it
before returning so an unsafe plan is never handed to a caller.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """GFS bucket counts plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of ``plan_retention``.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each
    kept artifact name to the rules that retained it.  ``protected`` names the
    artifacts kept by a safety rule (pinned or latest-N).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]
    protected: frozenset[str]
    reclaimed_bytes: int


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if not artifact.name:
            raise ValueError("artifact name must be non-empty")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
        moment = artifact.created_at
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(f"created_at must be timezone-aware: {artifact.name}")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"size_bytes must be a non-negative integer: {artifact.name}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` for duplicate names, naive timestamps or negative
    sizes.
    """
    items = list(artifacts)
    _validate(items)
    utc = {item.name: item.created_at.astimezone(timezone.utc) for item in items}
    ordered = sorted(items, key=lambda item: (utc[item.name], item.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def retain(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            retain(artifact, REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        retain(artifact, REASON_LATEST)
    protected = frozenset(reasons)

    for label, bucket_key in _GRANULARITIES:
        limit = getattr(policy, label)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(utc[artifact.name])
            if key not in buckets:
                buckets.add(key)
                retain(artifact, label)

    keep = tuple(item for item in ordered if item.name in reasons)
    prune = tuple(item for item in ordered if item.name not in reasons)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
        reclaimed_bytes=sum(item.size_bytes for item in prune),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact.

    Also checks that ``reclaimed_bytes`` matches the prune set.
    """
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact marked for deletion: {artifact.name}")
        if artifact.name in plan.protected:
            raise ValueError(f"protected artifact marked for deletion: {artifact.name}")
    if plan.reclaimed_bytes != sum(item.size_bytes for item in plan.prune):
        raise ValueError("reclaimed_bytes does not match the prune set")
