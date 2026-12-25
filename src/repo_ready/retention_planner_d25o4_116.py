"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into keep and prune sets.

Each GFS tier (hourly, daily, weekly, monthly) groups artifacts into UTC
calendar buckets: the hour, the day, the ISO week and the month of their
timestamp.  Walking from newest to oldest, a tier keeps the newest artifact of
each bucket until it has kept as many buckets as its configured count.  Tiers
are evaluated independently, so one artifact may satisfy several of them.

Two safety rules apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the newest ``keep_latest`` artifacts are always kept (the safety floor).

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so artifacts recorded in other offsets land in the right bucket.
The finished plan is checked by :func:`verify_plan`, which raises if a pinned
or protected artifact was ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "UnsafePlanError",
    "plan_retention",
    "verify_plan",
]

PINNED = "pinned"
LATEST = "latest"
PROTECTED_REASONS = frozenset({PINNED, LATEST})

_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


class UnsafePlanError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each GFS tier keeps, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of a retention run.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps every
    kept artifact name to the rules that kept it, e.g. ``("latest", "daily")``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected(self) -> tuple[Artifact, ...]:
        return tuple(a for a in self.keep if PROTECTED_REASONS & set(self.reasons.get(a.name, ())))


def _to_utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use an aware datetime")
    return ts.astimezone(timezone.utc)


def _newest_first(artifacts: Sequence[Artifact]) -> list[tuple[datetime, Artifact]]:
    stamped = [(_to_utc(a), a) for a in artifacts]
    stamped.sort(key=lambda pair: (pair[0], pair[1].name), reverse=True)
    return stamped


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    stamped = _newest_first(artifacts)
    reasons: dict[str, list[str]] = {a.name: [] for _, a in stamped}

    for _, artifact in stamped:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for _, artifact in stamped[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for ts, artifact in stamped:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(ts)
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    keep = tuple(a for _, a in stamped if reasons[a.name])
    prune = tuple(a for _, a in stamped if not reasons[a.name])
    plan = RetentionPlan(keep=keep, prune=prune, reasons={a.name: tuple(reasons[a.name]) for a in keep})
    verify_plan(plan, artifacts, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Sequence[Artifact], policy: RetentionPolicy) -> None:
    """Raise :class:`UnsafePlanError` if ``plan`` would delete a pinned or protected artifact."""
    protected = {a.name for _, a in _newest_first(artifacts)[: policy.keep_latest]}
    protected |= {a.name for a in artifacts if a.pinned}
    doomed = sorted(protected & {a.name for a in plan.prune})
    if doomed:
        raise UnsafePlanError(f"retention plan would delete protected artifacts: {', '.join(doomed)}")
    if len(plan.keep) + len(plan.prune) != len(artifacts):
        raise UnsafePlanError("retention plan does not account for every artifact exactly once")
