"""GFS retention planner for timestamped build artifacts.

Artifacts are classified into keep and prune sets using a
grandfather-father-son (GFS) scheme: the newest artifact of each of the most
recent ``hourly`` hours, ``daily`` days, ``weekly`` ISO weeks and ``monthly``
months is kept.  Buckets are computed in UTC, so timestamps must be
timezone-aware; naive datetimes are rejected rather than guessed at.

Two safety rules override the GFS counts:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts are always kept (the safety floor),
  even when every GFS count is zero.

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact is never handed out.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: tuple(ts.isocalendar())[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}

PINNED = "pinned"
LATEST = "latest"
PROTECTED_REASONS = frozenset({PINNED, LATEST})


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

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
    """GFS bucket counts plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*_BUCKET_KEYS, "keep_latest"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep and prune, newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def keep_names(self) -> frozenset[str]:
        return frozenset(artifact.name for artifact in self.keep)

    @property
    def prune_names(self) -> frozenset[str]:
        return frozenset(artifact.name for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` on duplicate artifact names.
    """
    ordered = sorted(artifacts, key=lambda a: (-a.created_at_utc.timestamp(), a.name))
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for period, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, period)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` is unsafe.

    A plan is unsafe when an artifact is both kept and pruned, or when a
    pinned or protected (latest-N) artifact is marked for deletion.
    """
    overlap = plan.keep_names & plan.prune_names
    if overlap:
        raise RetentionSafetyError(f"artifacts both kept and pruned: {sorted(overlap)}")
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionSafetyError(f"pinned artifact {artifact.name!r} marked for deletion")
        if PROTECTED_REASONS & set(plan.reasons.get(artifact.name, ())):
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")
