"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into a keep set and a prune
set.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so that the same instant always lands in the same bucket.

Each tier walks the artifacts newest first and keeps the newest artifact of
every distinct bucket until it has kept ``count`` buckets:

- ``hourly``: one artifact per UTC calendar hour;
- ``daily``: one artifact per UTC calendar day;
- ``weekly``: one artifact per ISO week (Monday to Sunday, UTC);
- ``monthly``: one artifact per UTC calendar month.

Tiers are evaluated independently, so one artifact may satisfy several of
them.  Two safety rules apply regardless of the tier counts, even when all of
them are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept.

Pinned and latest-N artifacts are *protected*.  Every plan is verified before
it is returned and a :class:`RetentionSafetyError` is raised if a protected
artifact would ever be pruned.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]

PINNED = "pinned"
LATEST = "latest"
PROTECTED_REASONS = frozenset({PINNED, LATEST})


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would prune a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]
    reclaimed_bytes: int

    def protected_names(self) -> frozenset[str]:
        return frozenset(
            name for name, why in self.reasons.items() if PROTECTED_REASONS.intersection(why)
        )


def _to_utc(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda t: (t.year, t.month, t.day, t.hour)),
    ("daily", lambda t: t.date()),
    ("weekly", lambda t: t.isocalendar()[:2]),
    ("monthly", lambda t: (t.year, t.month)),
)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use an aware datetime")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size {artifact.size_bytes}")


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if a pinned or protected artifact is pruned."""
    protected = plan.protected_names()
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} is marked for deletion")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    ordered = sorted(artifacts, key=lambda a: (_to_utc(a.created_at), a.name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)

    for tier, bucket_of in _TIERS:
        count = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= count:
                break
            bucket = bucket_of(_to_utc(artifact.created_at))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan)
    return plan
