"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son buckets (all in UTC):

- ``hourly``: newest artifact in each of the most recent N distinct hours;
- ``daily``: newest artifact in each of the most recent N distinct days;
- ``weekly``: newest artifact in each of the most recent N distinct ISO weeks
  (weeks start on Monday);
- ``monthly``: newest artifact in each of the most recent N distinct months.

An artifact is kept if any tier selects it. Two protections always apply and
can never be overridden by the counts:

- pinned artifacts are always kept;
- the ``min_latest`` newest artifacts overall are always kept (safety floor),
  even when every tier count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive datetimes are rejected rather than guessed at. The plan reports reclaimed
bytes (sum of sizes marked for pruning) and re-checks its own invariant that no
pinned or protected artifact is marked for deletion.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware. ``size_bytes`` is non-negative.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """Per-tier retention counts plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: tuple[Artifact, ...] = field(default=())

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def keep_bytes(self) -> int:
        """Total size of artifacts retained."""
        return sum(a.size_bytes for a in self.keep)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _bucket_keys(ts: datetime) -> dict[str, tuple]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _select_tier(
    ordered: list[tuple[Artifact, datetime]], tier: str, count: int
) -> set[str]:
    """Return names of newest artifacts in the ``count`` most recent buckets."""
    if count == 0:
        return set()
    selected: set[str] = set()
    seen: set[tuple] = set()
    for artifact, ts in ordered:  # newest first
        key = _bucket_keys(ts)[tier]
        if key in seen:
            continue
        seen.add(key)
        selected.add(artifact.name)
        if len(seen) >= count:
            break
    return selected


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Classify artifacts into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name as a deterministic tie-breaker.
    ordered = sorted(
        ((a, _utc(a)) for a in items),
        key=lambda pair: (pair[1], pair[0].name),
        reverse=True,
    )

    keep_names: set[str] = set()
    protected_names: set[str] = set()

    for artifact, _ in ordered[: policy.min_latest]:
        protected_names.add(artifact.name)
    for artifact in items:
        if artifact.pinned:
            protected_names.add(artifact.name)

    keep_names |= protected_names
    for tier in ("hourly", "daily", "weekly", "monthly"):
        keep_names |= _select_tier(ordered, tier, getattr(policy, tier))

    keep = tuple(a for a, _ in ordered if a.name in keep_names)
    prune = tuple(a for a, _ in ordered if a.name not in keep_names)
    protected = tuple(a for a, _ in ordered if a.name in protected_names)

    # Invariant check: protected artifacts must never be marked for deletion.
    if any(a.name in protected_names for a in prune):  # pragma: no cover
        raise RuntimeError("retention planner marked a protected artifact for deletion")

    return RetentionPlan(keep=keep, prune=prune, protected=protected)
