"""GFS (hourly/daily/weekly/monthly) retention planner for timestamped artifacts.

Given a set of build artifacts, :func:`plan_retention` decides which ones to
keep and which ones may be pruned.  Retention follows the grandfather-father-son
scheme: for each enabled granularity, the newest artifact in each of the most
recent ``N`` distinct buckets is kept.  Buckets are defined in UTC:

* hourly  -- calendar hour (``YYYY-MM-DD HH``)
* daily   -- calendar day
* weekly  -- ISO week (Monday start)
* monthly -- calendar month

Two protections override the bucket counts and can never be pruned:

* pinned artifacts (``Artifact.pinned``), and
* the ``min_latest`` newest artifacts (a safety floor), even when every
  retention count is zero.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections.abc import Iterable

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "verify_plan",
]

_UTC = timezone.utc


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``name`` is its unique identifier."""

    name: str
    timestamp: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        ts = self.timestamp
        if not isinstance(ts, datetime):
            raise TypeError(f"artifact {self.name!r}: timestamp must be a datetime")
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: timestamp must be timezone-aware")
        object.__setattr__(self, "timestamp", ts.astimezone(_UTC))
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning.  ``reasons`` maps each kept artifact to why it is kept."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _select_buckets(
    ordered: list[Artifact], granularity: str, count: int, reasons: dict[str, set[str]]
) -> None:
    """Keep the newest artifact of each of the ``count`` most recent buckets."""
    if count <= 0:
        return
    seen: list[tuple[int, ...]] = []
    for artifact in ordered:  # newest first
        key = _bucket_keys(artifact.timestamp)[granularity]
        if key in seen:
            continue
        seen.append(key)
        reasons[artifact.name].add(granularity)
        if len(seen) >= count:
            break


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (a.timestamp, a.name), reverse=True)
    reasons: dict[str, set[str]] = {a.name: set() for a in items}

    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.name].add("latest")
    for artifact in items:
        if artifact.pinned:
            reasons[artifact.name].add("pinned")
    for granularity in ("hourly", "daily", "weekly", "monthly"):
        _select_buckets(ordered, granularity, getattr(policy, granularity), reasons)

    keep = [a for a in ordered if reasons[a.name]]
    prune = [a for a in ordered if not reasons[a.name]]
    plan = RetentionPlan(
        keep=tuple(a.name for a in keep),
        prune=tuple(a.name for a in prune),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={a.name: tuple(sorted(reasons[a.name])) for a in keep},
    )
    problems = verify_plan(plan, items)
    if problems:
        raise RuntimeError("retention plan violates safety invariants: " + "; ".join(problems))
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> list[str]:
    """Return a list of safety violations (empty when the plan is safe).

    Checks that every artifact is classified exactly once, that no pinned
    artifact is marked for pruning, and that reclaimed bytes match the prune set.
    """
    items = list(artifacts)
    by_name = {a.name: a for a in items}
    problems: list[str] = []
    keep_set, prune_set = set(plan.keep), set(plan.prune)
    if keep_set & prune_set:
        problems.append("artifact both kept and pruned")
    if keep_set | prune_set != set(by_name):
        problems.append("plan does not cover every artifact exactly once")
    for name in prune_set:
        artifact = by_name.get(name)
        if artifact is None:
            problems.append(f"unknown artifact pruned: {name}")
        elif artifact.pinned:
            problems.append(f"pinned artifact marked for deletion: {name}")
    expected = sum(by_name[n].size_bytes for n in prune_set if n in by_name)
    if plan.reclaimed_bytes != expected:
        problems.append("reclaimed_bytes does not match pruned artifact sizes")
    return problems
