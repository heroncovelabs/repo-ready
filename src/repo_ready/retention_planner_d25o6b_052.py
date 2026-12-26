"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into a ``keep`` set and a
``prune`` set.  Timestamps must be timezone-aware; they are normalised to UTC
before any bucket is computed, so bucket boundaries are UTC midnight, UTC
top-of-hour, ISO weeks (Monday start, UTC) and UTC calendar months.

Policy semantics (applied newest-first):

- ``hourly``/``daily``/``weekly``/``monthly``: keep the newest artifact of each
  of the most recent N distinct buckets of that granularity.  ``0`` disables
  that granularity.
- ``latest_n``: a safety floor that always keeps the newest N artifacts, even
  when every retention count is zero.  Must be at least 1.
- ``pinned``: artifacts flagged as pinned are always kept.

Kept artifacts are never marked for deletion; ``RetentionPlan`` records the
reason(s) each artifact was kept, and ``reclaimed_bytes`` is the total size of
the pruned set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]

_GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is stored normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None \
                or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) \
                or self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be a non-negative int")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per granularity plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 1

    def __post_init__(self) -> None:
        for name in _GRANULARITIES:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if isinstance(self.latest_n, bool) or not isinstance(self.latest_n, int) \
                or self.latest_n < 1:
            raise ValueError("latest_n must be an int >= 1")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted newest-first.  ``reasons`` maps each kept
    artifact name to the sorted tuple of reasons it was kept for
    (``"pinned"``, ``"latest"``, ``"hourly"``, ``"daily"``, ``"weekly"``,
    ``"monthly"``).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _bucket_key(granularity: str, when: datetime) -> tuple[int, ...]:
    if granularity == "hourly":
        return (when.year, when.month, when.day, when.hour)
    if granularity == "daily":
        return (when.year, when.month, when.day)
    if granularity == "weekly":
        iso_year, iso_week, _ = when.isocalendar()
        return (iso_year, iso_week)
    if granularity == "monthly":
        return (when.year, when.month)
    raise ValueError(f"unknown granularity {granularity!r}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.  Raises ``RuntimeError``
    if an internal invariant would mark a pinned or latest-floor artifact for
    deletion (this should never happen).
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
    reasons: dict[str, set[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, set()).add(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.latest_n]:
        mark(artifact, "latest")

    for granularity in _GRANULARITIES:
        limit = getattr(policy, granularity)
        if limit == 0:
            continue
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            key = _bucket_key(granularity, artifact.created_at)
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen.add(key)
            mark(artifact, granularity)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)

    for artifact in prune:
        if artifact.pinned or artifact.name in reasons:
            raise RuntimeError(f"invariant violated: {artifact.name!r} marked for deletion")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(sorted(r)) for name, r in reasons.items()},
    )
