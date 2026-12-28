"""GFS (hourly/daily/weekly/monthly) retention planning for timestamped artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets:

- Every artifact is bucketed in UTC.  For each tier with a count ``N``, the
  newest artifact in each of the ``N`` most recent distinct buckets is kept
  (hour, UTC calendar day, ISO week, calendar month).
- The ``min_latest`` newest artifacts are always kept (safety floor), even
  when every tier count is zero.
- Artifacts whose names are in ``pins`` are always kept.

Nothing is deleted here; the plan only reports what would be pruned and how
many bytes that would reclaim.  ``verify_plan`` re-checks a plan against the
pins and the safety floor and raises ``RetentionPlanError`` on any violation.
Artifact timestamps must be timezone-aware; naive datetimes are rejected.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionPlanError",
    "plan_retention",
    "verify_plan",
]

TIERS = ("hourly", "daily", "weekly", "monthly")


class RetentionPlanError(ValueError):
    """Raised for invalid inputs or when a plan protects nothing it must."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``, created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionPlanError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionPlanError(
                f"artifact {self.name!r} timestamp must be timezone-aware"
            )
        if self.size_bytes < 0:
            raise RetentionPlanError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in (*TIERS, "min_latest"):
            value = getattr(self, field_name)
            if value < 0:
                raise RetentionPlanError(f"{field_name} must be >= 0, got {value}")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning.  ``reasons`` maps each kept name to its tags.

    Tags are ``"pin"``, ``"latest"``, and any of ``TIERS`` that selected it.
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    reasons: dict[str, frozenset[str]] = field(default_factory=dict, compare=False)


def _utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc)


_BUCKET_KEYS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda dt: (dt.year, dt.month, dt.day, dt.hour),
    "daily": lambda dt: (dt.year, dt.month, dt.day),
    "weekly": lambda dt: dt.isocalendar()[:2],
    "monthly": lambda dt: (dt.year, dt.month),
}


def _select_tier(
    ordered: list[tuple[datetime, Artifact]], tier: str, count: int
) -> set[str]:
    """Newest artifact of each of the ``count`` most recent buckets."""
    selected: set[str] = set()
    if count <= 0:
        return selected
    key = _BUCKET_KEYS[tier]
    seen: set[tuple[int, ...]] = set()
    for utc_dt, artifact in ordered:  # newest first
        bucket = key(utc_dt)
        if bucket in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(bucket)
        selected.add(artifact.name)
    return selected


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pins: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise RetentionPlanError("artifact names must be unique")

    # Newest first; ties broken by name so output is deterministic.
    ordered = sorted(
        ((_utc(a.created_at), a) for a in items),
        key=lambda pair: (pair[0], pair[1].name),
        reverse=True,
    )

    reasons: dict[str, set[str]] = {}

    def tag(name: str, label: str) -> None:
        reasons.setdefault(name, set()).add(label)

    pinned = set(pins)
    for name in names:
        if name in pinned:
            tag(name, "pin")
    for _, artifact in ordered[: policy.min_latest]:
        tag(artifact.name, "latest")
    for tier in TIERS:
        for name in _select_tier(ordered, tier, getattr(policy, tier)):
            tag(name, tier)

    keep = tuple(sorted(reasons))
    prune_names = sorted(set(names) - set(reasons))
    sizes = {a.name: a.size_bytes for a in items}
    return RetentionPlan(
        keep=keep,
        prune=tuple(prune_names),
        reclaimed_bytes=sum(sizes[n] for n in prune_names),
        reasons={n: frozenset(t) for n, t in reasons.items()},
    )


def verify_plan(
    plan: RetentionPlan,
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pins: Iterable[str] = (),
) -> int:
    """Check that no pinned or floor-protected artifact is marked for pruning.

    Returns the verified reclaimed byte count.  Raises ``RetentionPlanError``
    if a protected artifact is in ``plan.prune``, if the plan does not cover
    every artifact exactly once, or if the reclaimed byte count is wrong.
    """
    items = list(artifacts)
    all_names = {a.name for a in items}
    prune = set(plan.prune)
    if prune & set(plan.keep):
        raise RetentionPlanError("an artifact is both kept and pruned")
    if prune | set(plan.keep) != all_names:
        raise RetentionPlanError("plan does not cover every artifact exactly once")

    protected = set(pins)
    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)
    protected.update(a.name for a in ordered[: policy.min_latest])
    violated = sorted(prune & protected)
    if violated:
        raise RetentionPlanError(f"protected artifacts marked for pruning: {violated}")

    sizes = {a.name: a.size_bytes for a in items}
    expected = sum(sizes[n] for n in prune)
    if plan.reclaimed_bytes != expected:
        raise RetentionPlanError(
            f"reclaimed_bytes {plan.reclaimed_bytes} != expected {expected}"
        )
    return expected
