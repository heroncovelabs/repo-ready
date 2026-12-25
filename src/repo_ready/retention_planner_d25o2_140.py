"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using a
:class:`RetentionPolicy` with independent hourly, daily, weekly and monthly
counts.  For each tier the newest artifact of every distinct UTC bucket is kept,
walking from newest to oldest, until the tier's count of buckets is filled:

- hourly buckets are calendar hours (``YYYY-MM-DD HH``);
- daily buckets are calendar days;
- weekly buckets are ISO weeks (Monday through Sunday);
- monthly buckets are calendar months.

Two safety rules apply regardless of the tier counts, so they hold even when
every count is zero:

- artifacts with ``pinned=True`` are always kept;
- the ``keep_latest`` newest artifacts are always kept (the safety floor).

Timestamps must be timezone-aware; they are normalised to UTC before bucketing
so the same instant always lands in the same bucket whatever offset it was
recorded with.  Every plan is verified before it is returned: a plan that would
delete a pinned or floor-protected artifact raises :class:`RetentionSafetyError`.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(AssertionError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    timestamp: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per GFS tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps every
    kept artifact name to the rules that retained it, ``protected`` holds the
    names covered by a safety rule (pinned or latest-N floor).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _to_utc(artifact: Artifact) -> datetime:
    timestamp = artifact.timestamp
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use an aware datetime")
    return timestamp.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size_bytes")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    utc = {artifact.name: _to_utc(artifact) for artifact in items}
    # Newest first; the name breaks ties so equal timestamps order deterministically.
    ordered = sorted(items, key=lambda a: (utc[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {}
    protected: set[str] = set()

    def retain(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            retain(artifact, "pinned")
            protected.add(artifact.name)
    for artifact in ordered[: policy.keep_latest]:
        retain(artifact, "latest")
        protected.add(artifact.name)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(utc[artifact.name])
            if bucket not in buckets:
                buckets.add(bucket)
                retain(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"artifact {artifact.name!r} is protected but marked for deletion")
    overlap = {a.name for a in plan.keep} & {a.name for a in plan.prune}
    if overlap:
        raise RetentionSafetyError(f"artifacts marked both keep and prune: {sorted(overlap)}")
