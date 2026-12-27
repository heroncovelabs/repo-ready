"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set using
Grandfather-Father-Son style buckets:

- ``hourly``  keeps the newest artifact in each of the N most recent UTC hours
  that contain artifacts;
- ``daily``   the same per UTC calendar day;
- ``weekly``  the same per ISO week (Monday-based, UTC);
- ``monthly`` the same per UTC calendar month.

Independently of those counts, a *safety floor* keeps the ``min_latest``
newest artifacts, and *pinned* artifacts are always kept.  Protected artifacts
(pinned or within the floor) can never appear in the prune set, even when all
retention counts are zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps raise ``ValueError`` rather than being guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact and its on-disk size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per GFS tier plus the latest-N safety floor and pins."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 3
    pinned: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, label) < 0:
                raise ValueError(f"{label} must be >= 0")
        object.__setattr__(self, "pinned", frozenset(self.pinned))


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted newest first.  ``reasons`` maps each
    artifact name to the tiers/protections that kept it (empty for pruned).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _bucket_key(tier: str, ts: datetime) -> tuple[int, ...]:
    if tier == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if tier == "daily":
        return (ts.year, ts.month, ts.day)
    if tier == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    if tier == "monthly":
        return (ts.year, ts.month)
    raise ValueError(f"unknown tier {tier!r}")


def _tier_keepers(
    ordered: Sequence[Artifact], tier: str, count: int
) -> dict[str, str]:
    """Map artifact name -> tier for the newest artifact in each recent bucket."""
    if count == 0:
        return {}
    newest_per_bucket: dict[tuple[int, ...], Artifact] = {}
    for art in ordered:  # ordered newest first, so first hit is the newest
        newest_per_bucket.setdefault(_bucket_key(tier, art.created_at), art)
    # Buckets are ordered by recency of their newest artifact.
    chosen = list(newest_per_bucket.values())[:count]
    return {art.name: tier for art in chosen}


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    protected: set[str] = set()
    for art in ordered[: policy.min_latest]:
        protected.add(art.name)
        reasons[art.name].append("latest")
    for name in sorted(policy.pinned & set(names)):
        protected.add(name)
        reasons[name].append("pinned")

    for tier, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        for name, label in _tier_keepers(ordered, tier, count).items():
            reasons[name].append(label)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={n: tuple(r) for n, r in reasons.items()},
        protected=frozenset(protected),
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise ``AssertionError`` if any pinned or protected artifact is pruned."""
    pruned = {a.name for a in plan.prune}
    must_keep = set(plan.protected) | set(policy.pinned)
    violated = sorted(pruned & must_keep)
    if violated:
        raise AssertionError(f"protected artifacts marked for deletion: {violated}")
    kept = {a.name for a in plan.keep}
    if kept & pruned:
        raise AssertionError("artifact both kept and pruned")
