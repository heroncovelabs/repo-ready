"""GFS (hourly/daily/weekly/monthly) retention planner for timestamped artifacts.

``plan_retention`` classifies artifacts into a ``keep`` and a ``prune`` set:

- every artifact marked ``pinned`` is kept, regardless of policy;
- the ``latest_floor`` newest artifacts are kept even when every count is zero;
- for each granularity, the newest artifact in each of the ``N`` most recent
  distinct buckets is kept (hour, UTC calendar day, ISO week, UTC month).

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps are rejected rather than guessed. The planner never deletes
anything; ``RetentionPlan.reclaimed_bytes`` reports how much a caller would free
by pruning the ``prune`` set. Every plan is verified before it is returned, so
a pinned or floor-protected artifact can never appear in ``prune``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable


class RetentionSafetyError(RuntimeError):
    """Raised when a computed plan would prune a protected artifact."""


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
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        # Normalise to UTC so every later comparison and bucket is in UTC.
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_floor: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_floor"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _hour_bucket(dt: datetime) -> Hashable:
    return (dt.year, dt.month, dt.day, dt.hour)


def _day_bucket(dt: datetime) -> Hashable:
    return (dt.year, dt.month, dt.day)


def _week_bucket(dt: datetime) -> Hashable:
    iso_year, iso_week, _ = dt.isocalendar()
    return (iso_year, iso_week)


def _month_bucket(dt: datetime) -> Hashable:
    return (dt.year, dt.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify artifacts into keep/prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so output is deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")

    for artifact in ordered[: policy.latest_floor]:
        reasons[artifact.name].append("latest")

    for label, bucket_of in _GRANULARITIES:
        limit = getattr(policy, label)
        if limit == 0:
            continue
        seen: list[Hashable] = []
        for artifact in ordered:
            bucket = bucket_of(artifact.created_at)
            if bucket in seen:
                continue
            if len(seen) >= limit:
                break
            seen.append(bucket)
            reasons[artifact.name].append(label)

    keep = tuple(a.name for a in ordered if reasons[a.name])
    prune = tuple(a.name for a in ordered if not reasons[a.name])
    sizes = {a.name: a.size_bytes for a in ordered}
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(sizes[n] for n in prune),
        reasons={n: tuple(r) for n, r in reasons.items() if r},
    )
    verify_plan(plan, items, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` would prune a protected artifact
    or does not partition the artifact set exactly."""
    items = list(artifacts)
    all_names = {a.name for a in items}
    keep, prune = set(plan.keep), set(plan.prune)
    if keep & prune:
        raise RetentionSafetyError("artifact both kept and pruned")
    if keep | prune != all_names:
        raise RetentionSafetyError("plan does not cover every artifact exactly once")

    protected = {a.name for a in items if a.pinned}
    newest = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
    protected.update(a.name for a in newest[: policy.latest_floor])
    leaked = protected & prune
    if leaked:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {sorted(leaked)}")

    sizes = {a.name: a.size_bytes for a in items}
    if plan.reclaimed_bytes != sum(sizes[n] for n in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match pruned artifact sizes")
