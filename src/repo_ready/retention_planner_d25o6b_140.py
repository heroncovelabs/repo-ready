"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into ``keep`` and ``prune`` sets using a
:class:`RetentionPolicy` with hourly, daily, weekly and monthly counts.  For
each granularity the artifacts are walked newest first and the newest artifact
of every distinct UTC bucket is kept until that granularity's count is used
up.  Buckets are UTC calendar hours, UTC dates, ISO weeks (Monday start) and
UTC calendar months.

Two safety rules apply regardless of the counts, even when all of them are
zero:

- pinned artifacts are always kept;
- the newest ``keep_latest`` artifacts (the safety floor) are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so offsets never shift an artifact into the wrong bucket.  The
finished plan is checked with :func:`verify_plan`, which raises if a pinned or
protected artifact ended up in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*_BUCKET_KEYS, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; both sets are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected_names(self) -> frozenset[str]:
        """Names kept by a safety rule (pinned or latest-N floor)."""
        return frozenset(
            name for name, why in self.reasons.items() if "pinned" in why or "latest" in why
        )


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for deletion."""
    protected = plan.protected_names
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for granularity, bucket_key in _BUCKET_KEYS.items():
        remaining = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if remaining == 0:
                break
            key = bucket_key(artifact.created_at_utc)
            if key in seen:
                continue
            seen.add(key)
            reasons[artifact.name].append(granularity)
            remaining -= 1

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan
