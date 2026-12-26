"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune``
set using Grandfather-Father-Son buckets:

- ``hourly``: the newest artifact in each of the N most recent UTC hours that
  contain artifacts;
- ``daily``: the newest artifact in each of the N most recent UTC dates;
- ``weekly``: the newest artifact in each of the N most recent ISO weeks
  (Monday-start, UTC);
- ``monthly``: the newest artifact in each of the N most recent UTC months.

Protected artifacts are never pruned:

- artifacts marked ``pinned``;
- the ``min_latest`` newest artifacts (safety floor), even when every count
  is zero.

Timestamps must be timezone-aware; they are normalised to UTC. Naive datetimes
are rejected rather than guessed at. The planner is pure: it never touches the
filesystem.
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

DEFAULT_MIN_LATEST = 1


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``timestamp`` must be timezone-aware; it is converted to UTC on creation.
    """

    name: str
    timestamp: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        ts = self.timestamp
        if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: timestamp must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        object.__setattr__(self, "timestamp", ts.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = DEFAULT_MIN_LATEST

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, label)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{label} must be an int")
            if value < 0:
                raise ValueError(f"{label} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted newest first."""

    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reasons: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _bucket_key(ts: datetime, granularity: str) -> tuple:
    if granularity == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if granularity == "daily":
        return (ts.year, ts.month, ts.day)
    if granularity == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    if granularity == "monthly":
        return (ts.year, ts.month)
    raise ValueError(f"unknown granularity {granularity!r}")


def _select_buckets(
    ordered: Sequence[Artifact], granularity: str, count: int
) -> Dict[str, str]:
    """Map artifact name -> granularity label for the newest artifact per bucket.

    ``ordered`` must be sorted newest first. Only the ``count`` most recent
    distinct buckets are considered.
    """
    selected: Dict[str, str] = {}
    if count <= 0:
        return selected
    seen_buckets: List[tuple] = []
    for art in ordered:
        key = _bucket_key(art.timestamp, granularity)
        if key in seen_buckets:
            continue
        if len(seen_buckets) >= count:
            break
        seen_buckets.append(key)
        selected[art.name] = granularity
    return selected


def plan_retention(
    artifacts: Iterable[Artifact], policy: Optional[RetentionPolicy] = None
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names. An artifact is kept if
    it is pinned, is among the ``min_latest`` newest, or is the newest artifact
    of one of the selected GFS buckets. Everything else is pruned.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")

    # Newest first; name breaks ties so output is deterministic.
    ordered = sorted(items, key=lambda a: (a.timestamp, a.name), reverse=True)

    reasons: Dict[str, List[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for art in ordered:
        if art.pinned:
            mark(art.name, "pinned")
    for art in ordered[: policy.min_latest]:
        mark(art.name, "min_latest")
    for granularity, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        for name, label in _select_buckets(ordered, granularity, count).items():
            mark(name, label)

    keep: List[Artifact] = []
    prune: List[Artifact] = []
    for art in ordered:
        if art.name in reasons:
            keep.append(art)
        else:
            prune.append(art)

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reasons={k: tuple(v) for k, v in reasons.items()},
    )
