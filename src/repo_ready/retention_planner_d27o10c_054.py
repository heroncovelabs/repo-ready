"""GFS retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets using a
grandfather-father-son (GFS) scheme: for each granularity (hourly, daily,
weekly, monthly) the newest artifact of each of the most recent ``N``
populated buckets is kept.  Buckets are computed in UTC; weeks follow ISO 8601
(Monday start).  Timestamps must be timezone-aware so that artifacts produced
on machines in different zones are bucketed consistently.

Two safety rules override the GFS counts and apply even when every count is
zero: pinned artifacts are always kept, and the newest ``keep_latest``
artifacts are always kept.  :func:`verify_plan` re-checks these guarantees and
:func:`plan_retention` runs it before returning, so a plan that would delete a
pinned or protected artifact is never handed to the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"
HOURLY = "hourly"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"


class RetentionSafetyError(ValueError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Per-granularity bucket counts plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (HOURLY, DAILY, WEEKLY, MONTHLY, "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each
    kept artifact name to the rules that retained it, and ``protected`` holds
    the names covered by the pinned and latest-N safety rules.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        """Total bytes freed by deleting every artifact in ``prune``."""
        return sum(artifact.size_bytes for artifact in self.prune)


_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    HOURLY: lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    DAILY: lambda ts: ts.date(),
    WEEKLY: lambda ts: ts.isocalendar()[:2],
    MONTHLY: lambda ts: (ts.year, ts.month),
}


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    Raises ``ValueError`` for naive timestamps, negative sizes, or duplicate
    artifact names.
    """
    ordered = sorted(_validated(artifacts), key=lambda a: (a.created_at, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append(LATEST)
    protected = frozenset(reasons)

    for granularity, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                reasons.setdefault(artifact.name, []).append(granularity)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` deletes a protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected or artifact.name in kept:
            raise RetentionSafetyError(
                f"artifact {artifact.name!r} is protected but marked for deletion"
            )
    missing = plan.protected - kept
    if missing:
        raise RetentionSafetyError(f"protected artifacts missing from keep set: {sorted(missing)}")


def _validated(artifacts: Iterable[Artifact]) -> list[Artifact]:
    result: list[Artifact] = []
    names: set[str] = set()
    for artifact in artifacts:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)
        result.append(artifact)
    return result
