"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each artifact carries a timezone-aware creation timestamp, a size in bytes and
an optional ``pinned`` flag.  :func:`plan_retention` splits a collection of
artifacts into keep and prune sets according to a :class:`RetentionPolicy`:

* ``hourly``, ``daily``, ``weekly`` and ``monthly`` each keep the newest
  artifact of that many of the most recent UTC periods (clock hour, calendar
  day, ISO week, calendar month) that contain at least one artifact;
* ``keep_latest`` is a safety floor: the newest N artifacts are always kept,
  even when every period count is zero;
* pinned artifacts are always kept.

All timestamps are normalized to UTC before bucketing, so artifacts produced in
different time zones fall into the same periods.  Naive timestamps are
rejected because their bucket would be ambiguous.

The plan reports why each kept artifact survived and how many bytes pruning
reclaims.  :func:`verify_plan` re-checks that no pinned or safety-floor
artifact was marked for deletion; :func:`plan_retention` always runs it.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

PINNED = "pinned"
LATEST = "latest"

_BucketKey = Callable[[datetime], Hashable]

_TIERS: tuple[tuple[str, _BucketKey], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


class RetentionError(ValueError):
    """Raised for invalid input or a plan that would delete a protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a UTC-normalizable timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many periods each GFS tier keeps, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field) < 0:
                raise RetentionError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, newest first, with keep reasons and reclaimed bytes."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [artifact.name for artifact in self.keep],
            "prune": [artifact.name for artifact in self.prune],
            "reasons": {name: list(reasons) for name, reasons in self.reasons.items()},
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (-a.created_at.timestamp(), a.name))
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    protected: set[str] = set()
    for index, artifact in enumerate(ordered):
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
            protected.add(artifact.name)
        if index < policy.keep_latest:
            reasons[artifact.name].append(LATEST)
            protected.add(artifact.name)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(r) for name, r in reasons.items() if r},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionError` if a pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionError(f"protected artifact {artifact.name!r} marked for deletion")
