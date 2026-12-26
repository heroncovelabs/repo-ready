"""GFS-style retention planning for timestamped build artifacts.

Artifacts are classified into a ``keep`` set and a ``prune`` set using
grandfather-father-son buckets (hourly, daily, weekly, monthly).  For each
granularity with a count ``N > 0`` the newest artifact in each of the ``N``
most recent distinct buckets is kept.  Buckets are computed in UTC.

Two protections always apply, even when every retention count is zero:

* artifacts whose names are in ``pinned`` are never pruned;
* the ``min_latest`` newest artifacts (the latest-N safety floor) are never
  pruned.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  Planning is deterministic and independent of input ordering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

DEFAULT_MIN_LATEST = 1


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; ``size_bytes`` is non-negative.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime) or _utc(self.created_at) is None:
            raise ValueError(f"artifact {self.name!r} needs a timezone-aware created_at")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r} size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be non-negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = DEFAULT_MIN_LATEST

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted by name."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    protected: tuple[str, ...]
    reclaimed_bytes: int
    kept_bytes: int
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _utc(value: datetime) -> datetime | None:
    """Return ``value`` in UTC, or ``None`` if it is naive."""
    if value.tzinfo is None or value.utcoffset() is None:
        return None
    return value.astimezone(timezone.utc)


def _bucket_keys(moment: datetime) -> dict[str, tuple[Any, ...]]:
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        "hourly": (moment.year, moment.month, moment.day, moment.hour),
        "daily": (moment.year, moment.month, moment.day),
        "weekly": (iso_year, iso_week),
        "monthly": (moment.year, moment.month),
    }


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Classify artifacts into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names or invalid inputs.
    Pinned names that match no artifact are ignored.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")
    if not all(isinstance(a, Artifact) for a in items):
        raise ValueError("artifacts must be Artifact instances")

    pinned_set = frozenset(pinned)
    # Newest first; name breaks ties so output does not depend on input order.
    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def _mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for artifact in ordered[: policy.min_latest]:
        _mark(artifact.name, "latest")
    for name in sorted(pinned_set.intersection(names)):
        _mark(name, "pinned")

    for granularity in ("hourly", "daily", "weekly", "monthly"):
        count = getattr(policy, granularity)
        if count == 0:
            continue
        seen: list[tuple[Any, ...]] = []
        for artifact in ordered:
            key = _bucket_keys(_utc(artifact.created_at))[granularity]
            if key in seen:
                continue
            seen.append(key)
            if len(seen) > count:
                break
            _mark(artifact.name, granularity)

    keep = sorted(reasons)
    keep_set = set(keep)
    prune = sorted(a.name for a in items if a.name not in keep_set)
    protected = sorted(
        n for n in keep if any(r in ("latest", "pinned") for r in reasons[n])
    )
    sizes = {a.name: a.size_bytes for a in items}
    plan = RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        protected=tuple(protected),
        reclaimed_bytes=sum(sizes[n] for n in prune),
        kept_bytes=sum(sizes[n] for n in keep),
        reasons={n: tuple(reasons[n]) for n in keep},
    )
    verify_plan(plan, pinned=pinned_set)
    return plan


def verify_plan(plan: RetentionPlan, pinned: Iterable[str] = ()) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for pruning."""
    prune_set = set(plan.prune)
    blocked = (set(pinned) | set(plan.protected)) & prune_set
    if blocked:
        raise ValueError(
            f"{len(blocked)} pinned or protected artifact(s) marked for deletion"
        )
    if set(plan.keep) & prune_set:
        raise ValueError("artifact appears in both keep and prune sets")


__all__ = [
    "Artifact",
    "DEFAULT_MIN_LATEST",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]
