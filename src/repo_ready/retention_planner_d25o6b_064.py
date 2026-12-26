"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into a *keep* set and a *prune* set
according to a :class:`RetentionPolicy` with hourly, daily, weekly and monthly
counts.  Buckets are computed in UTC; naive timestamps are rejected so that no
artifact can silently land in the wrong bucket.

Rules, applied to artifacts sorted newest first:

- pinned artifacts are always kept;
- the newest ``min_latest`` artifacts are always kept (safety floor), even when
  every retention count is zero;
- for each granularity, the newest artifact of each of the most recent ``N``
  distinct buckets (hour, UTC day, ISO week, UTC month) is kept.

``RetentionPlan.reclaimed_bytes`` is the total size of the prune set.
``verify_plan`` re-checks a plan against its inputs and raises
:class:`RetentionSafetyError` if any protected artifact is marked for deletion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable, Mapping

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionSafetyError",
    "bucket_keys",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many distinct buckets of each granularity to keep, plus a safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are newest-first name tuples."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _hour_key(ts: datetime) -> tuple[int, int, int, int]:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple[int, int, int]:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple[int, int]:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> tuple[int, int]:
    return (ts.year, ts.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def bucket_keys(created_at: datetime) -> dict[str, tuple[int, ...]]:
    """Return the UTC bucket identifiers of ``created_at`` for each granularity."""
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    ts = created_at.astimezone(timezone.utc)
    return {name: fn(ts) for name, fn in _GRANULARITIES}


def _validate_artifacts(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
    # Newest first; name as a deterministic tie-breaker.
    items.sort(key=lambda a: (a.created_at, a.name), reverse=True)
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = _validate_artifacts(artifacts)
    counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }

    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    # Safety protections first: pins and the newest min_latest artifacts.
    for index, artifact in enumerate(items):
        if artifact.pinned:
            mark(artifact.name, "pinned")
        if index < policy.min_latest:
            mark(artifact.name, "latest")

    # GFS buckets: newest artifact of each of the most recent N distinct buckets.
    for granularity, key_fn in _GRANULARITIES:
        limit = counts[granularity]
        if limit == 0:
            continue
        seen_buckets: list[tuple[int, ...]] = []
        for artifact in items:
            key = key_fn(artifact.created_at)
            if key in seen_buckets:
                continue
            if len(seen_buckets) >= limit:
                break
            seen_buckets.append(key)
            mark(artifact.name, granularity)

    keep: list[str] = []
    prune: list[str] = []
    reclaimed = 0
    for artifact in items:
        if artifact.name in reasons:
            keep.append(artifact.name)
        else:
            prune.append(artifact.name)
            reclaimed += artifact.size_bytes

    plan = RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reclaimed_bytes=reclaimed,
        reasons={name: tuple(rs) for name, rs in reasons.items()},
    )
    verify_plan(plan, items)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Check that ``plan`` partitions ``artifacts`` and never prunes a protected one.

    Raises :class:`RetentionSafetyError` on any violation.
    """
    items = _validate_artifacts(artifacts)
    by_name = {a.name: a for a in items}
    keep_set, prune_set = set(plan.keep), set(plan.prune)
    if keep_set & prune_set:
        raise RetentionSafetyError("plan both keeps and prunes the same artifact")
    if keep_set | prune_set != set(by_name):
        raise RetentionSafetyError("plan does not partition the given artifacts")
    for name in plan.prune:
        if by_name[name].pinned:
            raise RetentionSafetyError(f"pinned artifact {name!r} marked for deletion")
    expected_reclaimed = sum(by_name[name].size_bytes for name in plan.prune)
    if plan.reclaimed_bytes != expected_reclaimed:
        raise RetentionSafetyError("reclaimed_bytes does not match pruned artifact sizes")
