"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets:

* every pinned artifact is kept;
* the newest ``keep_latest`` artifacts are kept as a safety floor;
* for each tier (``hourly``, ``daily``, ``weekly``, ``monthly``) the newest
  artifact of each of the ``N`` most recent UTC periods that contain an
  artifact is kept.  Weeks are ISO 8601 weeks.

Timestamps must be timezone-aware; they are converted to UTC before bucketing
so that artifacts recorded with different offsets land in the same periods.
Pinned artifacts and the latest-N floor are *protected*: :class:`RetentionPlan`
refuses to be constructed if any protected artifact would be pruned.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention"]

BucketKey = Callable[[datetime], tuple[int, ...]]

_TIERS: tuple[tuple[str, BucketKey], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: tuple(ts.isocalendar())[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many periods to retain per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of planning: kept and pruned artifacts, newest first.

    ``reasons`` maps each kept artifact name to the rules that retained it and
    ``protected`` holds the names of pinned and latest-N floor artifacts.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for artifact in self.prune:
            if artifact.pinned or artifact.name in self.protected:
                raise ValueError(f"protected artifact {artifact.name!r} marked for deletion")
        overlap = {a.name for a in self.keep} & {a.name for a in self.prune}
        if overlap:
            raise ValueError(f"artifacts both kept and pruned: {sorted(overlap)}")

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(
        artifacts,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.name),
        reverse=True,
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
    protected = frozenset(reasons)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                reasons.setdefault(artifact.name, []).append(tier)

    return RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
