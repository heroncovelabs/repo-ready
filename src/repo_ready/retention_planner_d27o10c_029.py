"""GFS-style retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son buckets (hourly, daily, weekly, monthly), in UTC:

- for each tier, the newest artifact in each of the most recent ``N`` distinct
  buckets is kept (hour = UTC hour, day = UTC date, week = ISO week starting
  Monday, month = calendar month);
- the newest ``min_latest`` artifacts are always kept as a safety floor, even
  when every tier count is zero;
- pinned artifacts are always kept, regardless of tier counts or age.

Nothing is deleted here; the planner only reports what would be pruned and how
many bytes that would reclaim.  Timestamps must be timezone-aware; naive
datetimes are rejected rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A single timestamped build artifact."""

    name: str
    timestamp: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 3

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of ``plan_retention``.

    ``keep`` and ``prune`` are sorted newest first.  ``reasons`` maps each kept
    artifact name to the sorted list of rules that retained it
    (``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly``, ``monthly``).
    """

    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reasons: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _bucket_key(tier: str, ts: datetime) -> Tuple[int, ...]:
    utc = ts.astimezone(timezone.utc)
    if tier == "hourly":
        return (utc.year, utc.month, utc.day, utc.hour)
    if tier == "daily":
        return (utc.year, utc.month, utc.day)
    if tier == "weekly":
        iso_year, iso_week, _ = utc.isocalendar()
        return (iso_year, iso_week)
    if tier == "monthly":
        return (utc.year, utc.month)
    raise ValueError(f"unknown tier {tier!r}")


def _select_tier(
    ordered: Sequence[Artifact], tier: str, count: int
) -> List[Artifact]:
    """Newest artifact in each of the ``count`` most recent buckets."""
    if count == 0:
        return []
    chosen: List[Artifact] = []
    seen_buckets: set = set()
    for artifact in ordered:  # newest first
        key = _bucket_key(tier, artifact.timestamp)
        if key in seen_buckets:
            continue
        seen_buckets.add(key)
        chosen.append(artifact)
        if len(chosen) == count:
            break
    return chosen


def plan_retention(
    artifacts: Iterable[Artifact], policy: Optional[RetentionPolicy] = None
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names, since the plan is keyed
    by name.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name as a deterministic tie-breaker.
    ordered = sorted(items, key=lambda a: (a.timestamp.astimezone(timezone.utc), a.name), reverse=True)

    reasons: Dict[str, set] = {}

    def mark(artifact: Artifact, rule: str) -> None:
        reasons.setdefault(artifact.name, set()).add(rule)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.min_latest]:
        mark(artifact, "latest")
    for tier in ("hourly", "daily", "weekly", "monthly"):
        for artifact in _select_tier(ordered, tier, getattr(policy, tier)):
            mark(artifact, tier)

    keep: List[Artifact] = []
    prune: List[Artifact] = []
    for artifact in ordered:
        if artifact.name in reasons:
            keep.append(artifact)
        else:
            prune.append(artifact)

    # Invariant: protected artifacts can never be marked for deletion.
    for artifact in prune:
        if artifact.pinned or artifact.name in reasons:
            raise AssertionError(f"protected artifact {artifact.name!r} marked for pruning")

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reasons={name: tuple(sorted(rules)) for name, rules in reasons.items()},
    )
