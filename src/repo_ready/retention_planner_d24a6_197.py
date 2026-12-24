"""GFS retention planner for timestamped build artifacts.

Artifacts are classified into keep and prune sets using grandfather-father-son
rules: for each of the hourly, daily, weekly (ISO week) and monthly
granularities, the newest artifact in each of the ``N`` most recent buckets is
kept.  All bucketing happens in UTC, so timestamps must be timezone-aware.

Two safety rules apply regardless of the configured counts: pinned artifacts
are always kept, and the newest ``keep_latest`` artifacts form a safety floor
that is never pruned.  :func:`verify_plan` re-checks both rules and that keep
and prune partition the input, and :func:`plan_retention` calls it before
returning.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"
HOURLY = "hourly"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"

PROTECTED_REASONS = frozenset({PINNED, LATEST})

_BUCKET_KEYS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    (HOURLY, lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    (DAILY, lambda ts: ts.date()),
    (WEEKLY, lambda ts: ts.isocalendar()[:2]),
    (MONTHLY, lambda ts: (ts.year, ts.month)),
)


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``, created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per granularity plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (HOURLY, DAILY, WEEKLY, MONTHLY, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes, or duplicate
    artifact names.
    """
    ordered = sorted(_validate(artifacts), key=_utc_sort_key, reverse=True)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for granularity, bucket_key in _BUCKET_KEYS:
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(_to_utc(artifact.created_at))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(granularity)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy) -> None:
    """Raise ``AssertionError`` if ``plan`` would delete a protected artifact.

    Protected artifacts are pinned ones and the newest ``policy.keep_latest``
    artifacts.  Also checks that keep and prune partition ``artifacts``.
    """
    ordered = sorted(artifacts, key=_utc_sort_key, reverse=True)
    protected = {artifact.name for artifact in ordered if artifact.pinned}
    protected.update(artifact.name for artifact in ordered[: policy.keep_latest])

    kept = {artifact.name for artifact in plan.keep}
    pruned = {artifact.name for artifact in plan.prune}
    if kept & pruned:
        raise AssertionError("artifact marked for both keep and prune")
    if kept | pruned != {artifact.name for artifact in ordered}:
        raise AssertionError("plan does not cover exactly the input artifacts")
    if protected & pruned:
        raise AssertionError("protected artifact marked for deletion")


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    names: set[str] = set()
    for artifact in items:
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name: {artifact.name}")
        names.add(artifact.name)
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name} has a negative size")
    return items


def _to_utc(timestamp: datetime) -> datetime:
    return timestamp.astimezone(timezone.utc)


def _utc_sort_key(artifact: Artifact) -> tuple[datetime, str]:
    return (_to_utc(artifact.created_at), artifact.name)
