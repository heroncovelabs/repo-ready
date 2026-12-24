"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each artifact has a unique name, a timezone-aware creation time, a size in
bytes and an optional ``pinned`` flag.  :func:`plan_retention` splits the
artifacts into a keep set and a prune set according to a
:class:`RetentionPolicy`:

* ``hourly``, ``daily``, ``weekly`` and ``monthly`` give how many distinct
  UTC buckets of each granularity to retain.  Walking from newest to oldest,
  the newest artifact of each bucket is kept until the count is reached.
  Weeks are ISO weeks (Monday start); all buckets are computed in UTC, so the
  same instant always lands in the same bucket whatever its original offset.
* ``keep_latest`` is a safety floor: the newest N artifacts are always kept,
  even when every GFS count is zero.
* Pinned artifacts are always kept.

The resulting :class:`RetentionPlan` records why each artifact was kept and
how many bytes pruning would reclaim.  Before returning, the plan is verified
so that no pinned or floor-protected artifact can ever end up in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Keep/prune split, newest first, with keep reasons per artifact name."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    def verify(self) -> None:
        """Raise ``AssertionError`` if a pinned or protected artifact is pruned."""
        for artifact in self.prune:
            if artifact.pinned or self.reasons.get(artifact.name):
                raise AssertionError(
                    f"protected artifact {artifact.name!r} marked for deletion"
                )


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(
        artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True
    )
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for granularity, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, granularity)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(granularity)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(r) for name, r in reasons.items() if r},
    )
    plan.verify()
    return plan
