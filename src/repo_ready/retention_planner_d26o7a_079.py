"""GFS (hourly/daily/weekly/monthly) retention planning for timestamped artifacts.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune`` set:

- Each of the ``hourly``, ``daily``, ``weekly`` and ``monthly`` counts keeps the
  newest artifact in each of the most recent N distinct UTC buckets (hour,
  day, ISO week, or calendar month).  A count of zero keeps nothing for that
  rule.
- The ``latest_n`` safety floor always keeps the newest N artifacts, even when
  every retention count is zero.
- Pinned artifacts are always kept, regardless of age or counts.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps are rejected rather than guessed.  The result reports the
bytes reclaimed by pruning and is checked so that no pinned or floor-protected
artifact can appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
]


class RetentionSafetyError(RuntimeError):
    """Raised if a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``, created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts. All values must be non-negative integers."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of ``plan_retention``; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str] = field(default_factory=frozenset)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _bucket_keys(created_at: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = created_at.isocalendar()
    return {
        "hourly": (created_at.year, created_at.month, created_at.day, created_at.hour),
        "daily": (created_at.year, created_at.month, created_at.day),
        "weekly": (iso_year, iso_week),
        "monthly": (created_at.year, created_at.month),
    }


def _newest_per_bucket(ordered: Sequence[Artifact], count: int, level: str) -> set[str]:
    """Names of the newest artifact in each of the ``count`` most recent buckets."""
    selected: set[str] = set()
    seen: list[tuple[int, ...]] = []
    for artifact in ordered:  # newest first, so first hit per bucket is the newest
        key = _bucket_keys(artifact.created_at)[level]
        if key in seen:
            continue
        if len(seen) == count:
            break
        seen.append(key)
        selected.add(artifact.name)
    return selected


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` for duplicate artifact names or unknown pins.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    pin_set = frozenset(pinned)
    unknown = pin_set - set(names)
    if unknown:
        raise ValueError(f"pinned names not among artifacts: {sorted(unknown)}")

    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)

    floor = {a.name for a in ordered[: policy.latest_n]}
    protected = frozenset(pin_set | floor)

    retained: set[str] = set(protected)
    for level in ("hourly", "daily", "weekly", "monthly"):
        retained |= _newest_per_bucket(ordered, getattr(policy, level), level)

    keep = tuple(a for a in ordered if a.name in retained)
    prune = tuple(a for a in ordered if a.name not in retained)

    for artifact in prune:
        if artifact.name in protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for pruning")

    return RetentionPlan(keep=keep, prune=prune, protected=protected)
