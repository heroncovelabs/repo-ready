"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into a
``keep`` set and a ``prune`` set according to a :class:`RetentionPolicy`.

All timestamps must be timezone-aware; they are normalised to UTC before
bucketing so that artifacts produced in different offsets land in the same
hour, day, ISO week or calendar month.  For each granularity the newest
artifact of each of the ``N`` most recent non-empty buckets is kept.

Two safety rules apply regardless of the GFS counts, even when every count is
zero:

- artifacts with ``pinned=True`` are always kept;
- the newest ``keep_latest`` artifacts form a safety floor and are always kept.

The finished plan is verified before it is returned: if any pinned or
protected artifact would be pruned, :class:`RetentionSafetyError` is raised
instead of handing back a destructive plan.  ``reclaimed_bytes`` is the total
size of the pruned artifacts.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size {self.size_bytes}")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    reclaimed_bytes: int


def _hour_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> Hashable:
    return ts.date()


def _week_key(ts: datetime) -> Hashable:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _month_key(ts: datetime) -> Hashable:
    return (ts.year, ts.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each
    kept artifact name to the rules that retained it (``pinned``, ``latest``,
    ``hourly``, ``daily``, ``weekly``, ``monthly``).
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [a.name for a in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def retain(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            retain(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        retain(artifact, "latest")

    for rule, bucket_key in _GRANULARITIES:
        limit = getattr(policy, rule)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                retain(artifact, rule)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    _verify_safe(ordered, prune, policy)

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items()},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )


def _verify_safe(ordered: list[Artifact], prune: tuple[Artifact, ...], policy: RetentionPolicy) -> None:
    protected = {a.name for a in ordered[: policy.keep_latest]}
    protected.update(a.name for a in ordered if a.pinned)
    violations = sorted(a.name for a in prune if a.name in protected)
    if violations:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {', '.join(violations)}")
