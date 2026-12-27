"""GFS (hourly/daily/weekly/monthly) retention planner for build artifacts.

``plan_retention`` classifies timestamped artifacts into a keep set and a
prune set.  Each artifact is bucketed in UTC by hour, day, ISO week and
month.  For every tier the newest artifact of each of the most recent
``hourly``/``daily``/``weekly``/``monthly`` buckets is kept (the classic
grandfather-father-son scheme).

Two protections are applied on top of the counts and can never be overridden
by a zero retention count:

* pinned artifacts are always kept;
* the ``min_latest`` newest artifacts form a safety floor and are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive datetimes are rejected rather than guessed at.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

UTC = timezone.utc

REASON_PINNED = "pinned"
REASON_LATEST = "latest-floor"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per GFS tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _to_utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(UTC)


def _bucket_keys(moment: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        REASON_HOURLY: (moment.year, moment.month, moment.day, moment.hour),
        REASON_DAILY: (moment.year, moment.month, moment.day),
        REASON_WEEKLY: (iso_year, iso_week),
        REASON_MONTHLY: (moment.year, moment.month),
    }


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Output order is newest first.  ``reasons`` maps each kept artifact name to
    the rules that protected it.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=_to_utc, reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    limits = {
        REASON_HOURLY: policy.hourly,
        REASON_DAILY: policy.daily,
        REASON_WEEKLY: policy.weekly,
        REASON_MONTHLY: policy.monthly,
    }
    for tier, limit in limits.items():
        if limit == 0:
            continue
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            key = _bucket_keys(_to_utc(artifact))[tier]
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen.add(key)
            reasons[artifact.name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(r) for name, r in reasons.items() if r},
    )


def assert_protected_kept(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise ``AssertionError`` if a pinned or latest-N floor artifact is pruned.

    The floor is recomputed from ``policy`` and the artifact list, independently
    of the plan's own reasons, so a buggy plan cannot vouch for itself.
    """
    pruned = {a.name for a in plan.prune}
    items = list(artifacts)
    for artifact in items:
        if artifact.pinned and artifact.name in pruned:
            raise AssertionError(f"pinned artifact {artifact.name!r} marked for deletion")
    newest = sorted(items, key=_to_utc, reverse=True)[: policy.min_latest]
    for artifact in newest:
        if artifact.name in pruned:
            raise AssertionError(f"latest-floor artifact {artifact.name!r} marked for deletion")


__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "assert_protected_kept",
    "REASON_PINNED",
    "REASON_LATEST",
    "REASON_HOURLY",
    "REASON_DAILY",
    "REASON_WEEKLY",
    "REASON_MONTHLY",
]
