"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each of the
hourly, daily, weekly and monthly tiers the newest artifact in each of the
most recent ``N`` distinct buckets is kept.  Buckets are computed in UTC, so
artifacts stamped in other time zones are compared on a single timeline;
weeks follow ISO-8601 (Monday start).

Two safety rules apply regardless of the tier counts: pinned artifacts are
always kept, and so are the ``keep_latest`` newest artifacts.  The finished
plan is checked by ``verify_plan`` before it is returned, so a protected
artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"
TIERS = ("hourly", "daily", "weekly", "monthly")

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must not be empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*TIERS, "keep_latest"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Both sets are ordered newest first.  ``reasons`` maps each kept artifact
    name to the rules that retained it.  Raises ``ValueError`` on duplicate
    artifact names.
    """
    ordered = sorted(artifacts, key=lambda a: (-a.created_utc.timestamp(), a.name))
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier in TIERS:
        bucket_key = _BUCKET_KEYS[tier]
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` prunes a pinned or protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected or artifact.name in kept:
            raise RetentionSafetyError(f"artifact {artifact.name!r} must not be pruned")
