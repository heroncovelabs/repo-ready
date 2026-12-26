"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune`` set:

- **hourly / daily / weekly / monthly** tiers: for each tier with count ``N``,
  the ``N`` most recent distinct UTC buckets (hour, day, ISO week starting
  Monday, or calendar month) that contain artifacts each keep their newest
  artifact.
- **latest-N floor** (``min_latest``): the newest ``min_latest`` artifacts are
  always kept, even when every tier count is zero.
- **pins**: artifacts with ``pinned=True`` are always kept.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected rather than guessed at.  Every plan is checked by
``verify_plan`` before it is returned, so a pinned or floor-protected artifact
can never appear in ``prune``.  ``reclaimed_bytes`` is the sum of the sizes of
the pruned artifacts.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

TIERS = ("hourly", "daily", "weekly", "monthly")


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies."""


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``, created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if not isinstance(self.created_at, datetime):
            raise RetentionError(f"{self.name}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"{self.name}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"{self.name}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise RetentionError(f"{self.name}: size_bytes must be non-negative")
        # Normalise to UTC so bucket arithmetic is unambiguous.
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of recent buckets to keep per tier, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in (*TIERS, "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise RetentionError(f"{field_name} must be an int")
            if value < 0:
                raise RetentionError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``reasons`` maps each kept name to why it is kept."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def keep_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.keep)

    @property
    def prune_names(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.prune)


def _bucket_key(tier: str, when: datetime) -> Hashable:
    if tier == "hourly":
        return (when.year, when.month, when.day, when.hour)
    if tier == "daily":
        return when.date()
    if tier == "weekly":
        iso = when.date().isocalendar()
        return (iso[0], iso[1])
    if tier == "monthly":
        return (when.year, when.month)
    raise RetentionError(f"unknown tier: {tier}")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    return sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)


def _tier_keepers(artifacts: list[Artifact], tier: str, count: int) -> dict[str, str]:
    """Map kept artifact name -> reason for one tier (newest per bucket)."""
    if count == 0:
        return {}
    newest_per_bucket: dict[Hashable, Artifact] = {}
    for artifact in artifacts:  # already newest first
        newest_per_bucket.setdefault(_bucket_key(tier, artifact.created_at), artifact)
    # Buckets ordered newest first, because artifacts were sorted newest first.
    selected = list(newest_per_bucket.values())[:count]
    return {a.name: f"{tier}" for a in selected}


def protected_names(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> frozenset[str]:
    """Names that must never be pruned: pinned artifacts and the latest-N floor."""
    ordered = _newest_first(artifacts)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.min_latest])
    return frozenset(protected)


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Independently re-check ``plan`` against the inputs and ``policy``.

    Raises ``RetentionSafetyError`` if keep and prune do not partition the
    inputs, if any pinned or latest-N floor artifact is marked for deletion,
    or if ``reclaimed_bytes`` does not equal the total size of pruned artifacts.
    """
    artifacts = list(artifacts)
    all_names = {a.name for a in artifacts}
    keep_names = set(plan.keep_names)
    prune_names = set(plan.prune_names)
    if keep_names & prune_names:
        raise RetentionSafetyError("artifact both kept and pruned")
    if keep_names | prune_names != all_names or len(plan.keep) + len(plan.prune) != len(all_names):
        raise RetentionSafetyError("plan does not partition the input artifacts")
    pinned_names = {a.name for a in artifacts if a.pinned}
    doomed_pinned = prune_names & pinned_names
    if doomed_pinned:
        raise RetentionSafetyError(
            f"pinned artifact marked for deletion: {sorted(doomed_pinned)[0]}"
        )
    doomed_protected = prune_names & protected_names(artifacts, policy)
    if doomed_protected:
        raise RetentionSafetyError(
            f"latest-N protected artifact marked for deletion: {sorted(doomed_protected)[0]}"
        )
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match pruned sizes")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")
    ordered = _newest_first(items)

    reasons: dict[str, list[str]] = {}

    def add(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            add(artifact.name, "pinned")
    for artifact in ordered[: policy.min_latest]:
        add(artifact.name, "latest")
    for tier in TIERS:
        for name, reason in _tier_keepers(ordered, tier, getattr(policy, tier)).items():
            add(name, reason)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={name: tuple(rs) for name, rs in reasons.items()},
    )
    verify_plan(plan, items, policy)
    return plan
