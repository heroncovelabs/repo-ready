"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into keep and prune sets.  Timestamps
must be timezone-aware and are normalized to UTC before bucketing, so the
result does not depend on the offset an artifact was recorded with.

Each tier of a :class:`RetentionPolicy` keeps the newest artifact of each of
its most recent ``count`` buckets that contain an artifact:

* ``hourly``  - one per UTC calendar hour
* ``daily``   - one per UTC calendar day
* ``weekly``  - one per ISO-8601 week (weeks start on Monday)
* ``monthly`` - one per UTC calendar month

Independently of the tiers, pinned artifacts and the ``keep_latest`` newest
artifacts are always kept, even when every tier count is zero.  Before a plan
is returned, :func:`verify_plan` re-checks that nothing pinned or protected is
marked for deletion and raises :class:`RetentionSafetyError` otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
TIERS = ("hourly", "daily", "weekly", "monthly")


class RetentionError(ValueError):
    """Raised for malformed artifacts or policies."""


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
        if not isinstance(self.name, str) or not self.name.strip():
            raise RetentionError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise RetentionError(f"{self.name}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise RetentionError(f"{self.name}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"{self.name}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise RetentionError(f"{self.name}: size_bytes must be non-negative")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per GFS tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*TIERS, "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionError(f"{field} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps the name
    of every kept artifact to the rules that kept it.  ``protected`` holds the
    names kept by the safety rules (pinned or latest-N).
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


_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier in TIERS:
        count = getattr(policy, tier)
        bucket_key = _BUCKET_KEYS[tier]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    unsafe = sorted(
        artifact.name
        for artifact in plan.prune
        if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise RetentionSafetyError(
            "plan would delete pinned or protected artifacts: " + ", ".join(unsafe)
        )
