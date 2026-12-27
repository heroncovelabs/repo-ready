"""Plan GFS (hourly/daily/weekly/monthly) retention for timestamped artifacts.

``plan_retention`` splits artifacts into ``keep`` and ``prune`` sets without
touching the filesystem.  Timestamps must be timezone-aware; they are
normalised to UTC before bucketing, so the bucket boundaries are UTC midnight
(days), Monday 00:00 UTC (ISO weeks), the first of the month (months) and the
top of the hour (hours).

Protection rules, applied in order:

- artifacts whose names are in ``pinned`` are always kept;
- the ``min_latest`` newest artifacts are always kept (safety floor), even
  when every retention count is zero;
- for each tier, the newest artifact in each of the ``N`` most recent buckets
  is kept, where ``N`` is that tier's count in ``RetentionPolicy``.

``RetentionPlan.reclaimed_bytes`` is the sum of sizes of pruned artifacts.
``find_protection_violations`` independently re-checks a plan against the pins
and the safety floor; ``plan_retention`` raises ``RetentionSafetyError`` if the
check ever fails.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionSafetyError",
    "find_protection_violations",
    "plan_retention",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a computed plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of most-recent buckets to keep per tier, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for label, value in self.as_dict().items():
            if value < 0:
                raise ValueError(f"{label} must be >= 0, got {value}")

    def as_dict(self) -> dict[str, int]:
        return {
            "hourly": self.hourly,
            "daily": self.daily,
            "weekly": self.weekly,
            "monthly": self.monthly,
            "min_latest": self.min_latest,
        }


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: names to keep and names to prune, both sorted."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    kept_bytes: int
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _bucket_keys(created_at: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = created_at.isocalendar()
    return {
        "hourly": (created_at.year, created_at.month, created_at.day, created_at.hour),
        "daily": (created_at.year, created_at.month, created_at.day),
        "weekly": (iso_year, iso_week),
        "monthly": (created_at.year, created_at.month),
    }


def _sort_newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    return sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    pinned_set = frozenset(pinned)
    ordered = _sort_newest_first(items)
    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for artifact in ordered:
        if artifact.name in pinned_set:
            mark(artifact.name, "pinned")

    for artifact in ordered[: policy.min_latest]:
        mark(artifact.name, "latest")

    tier_counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for tier, count in tier_counts.items():
        if count == 0:
            continue
        newest_per_bucket: dict[tuple[int, ...], Artifact] = {}
        for artifact in ordered:  # newest first, so first hit is the bucket's newest
            key = _bucket_keys(artifact.created_at)[tier]
            newest_per_bucket.setdefault(key, artifact)
        # Buckets are ordered by their newest artifact, most recent first.
        selected = sorted(
            newest_per_bucket.values(),
            key=lambda a: (a.created_at, a.name),
            reverse=True,
        )[:count]
        for artifact in selected:
            mark(artifact.name, tier)

    keep_names = set(reasons)
    keep = tuple(sorted(keep_names))
    prune_items = [a for a in items if a.name not in keep_names]
    prune = tuple(sorted(a.name for a in prune_items))
    reclaimed = sum(a.size_bytes for a in prune_items)
    kept_bytes = sum(a.size_bytes for a in items if a.name in keep_names)

    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed,
        kept_bytes=kept_bytes,
        reasons={name: tuple(sorted(set(r))) for name, r in sorted(reasons.items())},
    )

    violations = find_protection_violations(plan, items, policy, pinned_set)
    if violations:
        raise RetentionSafetyError(
            "plan would delete protected artifacts: " + ", ".join(violations)
        )
    return plan


def find_protection_violations(
    plan: RetentionPlan,
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> list[str]:
    """Return names that ``plan`` prunes despite being pinned or in the latest-N floor."""
    pinned_set = frozenset(pinned)
    protected = set(pinned_set)
    if policy.min_latest > 0:
        newest = _sort_newest_first(artifacts)[: policy.min_latest]
        protected.update(a.name for a in newest)
    prune = set(plan.prune)
    return sorted(prune & protected)
