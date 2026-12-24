"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each tier
(hourly, daily, weekly, monthly) the newest artifact of each of the ``N`` most
recent UTC buckets that contain artifacts is kept, where buckets are calendar
hours, calendar days, ISO weeks (Monday start), and calendar months.

Two safety rules apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing.  The finished plan is checked by ``verify_plan`` so a pinned or
protected artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies, or an unsafe plan."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each tier keeps, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of ``plan_retention``.

    ``keep`` and ``prune`` are ordered newest first; ``reasons`` maps each kept
    artifact name to the rules that kept it, in the order ``pinned``,
    ``latest``, ``hourly``, ``daily``, ``weekly``, ``monthly``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _utc(artifact: Artifact) -> datetime:
    created_at = artifact.created_at
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise RetentionError(f"artifact {artifact.name!r} has a naive timestamp")
    return created_at.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact], policy: RetentionPolicy) -> None:
    for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
        if getattr(policy, field) < 0:
            raise RetentionError(f"policy {field} must not be negative")
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise RetentionError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.size_bytes < 0:
            raise RetentionError(f"artifact {artifact.name!r} has a negative size")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    _validate(items, policy)
    stamped = sorted(
        ((_utc(a), a) for a in items),
        key=lambda pair: (pair[0], pair[1].name),
        reverse=True,
    )

    reasons: dict[str, list[str]] = {}
    for index, (_, artifact) in enumerate(stamped):
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append(PINNED)
        if index < policy.keep_latest:
            reasons.setdefault(artifact.name, []).append(LATEST)
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for ts, artifact in stamped:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(ts)
            if bucket not in buckets:
                buckets.add(bucket)
                reasons.setdefault(artifact.name, []).append(tier)

    plan = RetentionPlan(
        keep=tuple(a for _, a in stamped if a.name in reasons),
        prune=tuple(a for _, a in stamped if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionError`` if a pinned or protected artifact would be pruned."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected or artifact.name in kept:
            raise RetentionError(f"protected artifact {artifact.name!r} marked for deletion")
