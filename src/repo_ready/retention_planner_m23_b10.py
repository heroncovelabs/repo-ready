"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each :class:`Artifact` carries a unique name, a timezone-aware creation time
and a size in bytes.  :func:`plan_retention` splits a collection of artifacts
into *keep* and *prune* sets according to a :class:`RetentionPolicy`:

* ``hourly``/``daily``/``weekly``/``monthly``: for each tier, the newest
  artifact of each of the ``N`` most recent distinct buckets is kept.  Buckets
  are computed in UTC: a calendar hour, a calendar day, an ISO week (Monday to
  Sunday) and a calendar month respectively.
* ``keep_latest``: a safety floor, the ``N`` newest artifacts are always kept,
  even when every tier count is zero.
* pinned artifacts are always kept, regardless of the policy.

The resulting :class:`RetentionPlan` reports why each artifact is kept, how
many bytes pruning reclaims, and is checked by :func:`verify_plan` so that no
pinned or safety-floor artifact is ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

TIERS: tuple[str, ...] = ("hourly", "daily", "weekly", "monthly")

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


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
    """Per-tier bucket counts plus a latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*TIERS, "keep_latest"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Keep/prune partition, newest first, with keep reasons per artifact."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [artifact.name for artifact in self.keep],
            "prune": [artifact.name for artifact in self.prune],
            "reasons": {name: list(why) for name, why in self.reasons.items()},
            "protected": sorted(self.protected),
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"artifact {artifact.name!r} is protected but marked for deletion"
            )


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Partition ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(
        artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    protected: set[str] = set()

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
            protected.add(artifact.name)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
        protected.add(artifact.name)

    for tier in TIERS:
        limit = getattr(policy, tier)
        bucket_key = _BUCKET_KEYS[tier]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan
