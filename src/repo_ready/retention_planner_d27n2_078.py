"""GFS retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets using a
grandfather-father-son policy: for each of the hourly, daily, weekly and
monthly periods, the newest artifact of each of the N most recent buckets
(that contain at least one artifact) is kept.  Buckets are computed in UTC;
weeks follow ISO 8601 (Monday start, ISO week-numbering year).

Two safety rules always apply, even when every period count is zero:

* pinned artifacts are never pruned;
* the ``keep_latest`` newest artifacts are never pruned.

The resulting plan is verified before it is returned so a protected
artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"

_BUCKET_KEYS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (REASON_HOURLY, lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    (REASON_DAILY, lambda ts: ts.date()),
    (REASON_WEEKLY, lambda ts: ts.isocalendar()[:2]),
    (REASON_MONTHLY, lambda ts: (ts.year, ts.month)),
)


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per period plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    def count_for(self, period: str) -> int:
        return getattr(self, period)


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`; both sets are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected(self) -> frozenset[str]:
        """Names of artifacts kept by a safety rule (pinned or latest-N)."""
        return frozenset(
            name
            for name, reasons in self.reasons.items()
            if REASON_PINNED in reasons or REASON_LATEST in reasons
        )


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes or duplicate
    artifact names.
    """
    ordered = _validated_newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for period, bucket_key in _BUCKET_KEYS:
        limit = policy.count_for(period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(_utc(artifact.created_at))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise ``AssertionError`` if ``plan`` would delete a protected artifact."""
    newest = sorted(plan.keep + plan.prune, key=_sort_key)[: policy.keep_latest]
    floor = {artifact.name for artifact in newest}
    for artifact in plan.prune:
        if artifact.pinned:
            raise AssertionError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in floor:
            raise AssertionError(f"latest artifact {artifact.name!r} marked for deletion")


def _validated_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    names: set[str] = set()
    result: list[Artifact] = []
    for artifact in artifacts:
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
        result.append(artifact)
    return sorted(result, key=_sort_key)


def _sort_key(artifact: Artifact) -> tuple[float, str]:
    return (-_utc(artifact.created_at).timestamp(), artifact.name)


def _utc(timestamp: datetime) -> datetime:
    return timestamp.astimezone(timezone.utc)
