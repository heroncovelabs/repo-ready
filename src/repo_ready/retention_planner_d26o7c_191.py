"""Plan artifact retention without performing any deletions."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

def _nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")

@dataclass(frozen=True)
class Artifact:
    """A build artifact with a unique ID and an aware timestamp."""

    id: str
    timestamp: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("artifact id must be a nonempty string")
        if not isinstance(self.timestamp, datetime):
            raise TypeError("artifact timestamp must be a datetime")
        if self.timestamp.utcoffset() is None:
            raise ValueError("artifact timestamp must be timezone-aware")
        _nonnegative_int(self.size_bytes, "size_bytes")
        if not isinstance(self.pinned, bool):
            raise TypeError("pinned must be a bool")

@dataclass(frozen=True)
class RetentionPolicy:
    """Number of occupied UTC buckets to keep at each tier.

    The latest ``min_latest`` artifacts are protected independently of the
    bucket counts and pins. Set a tier's count to zero to disable that tier.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            _nonnegative_int(getattr(self, name), name)

@dataclass(frozen=True)
class RetentionPlan:
    """A partition of the input inventory and its projected byte savings."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int

def _utc_buckets(timestamp: datetime) -> tuple[tuple[int, ...], ...]:
    day = (timestamp.year, timestamp.month, timestamp.day)
    iso_year, iso_week, _ = timestamp.isocalendar()
    return (day + (timestamp.hour,), day, (iso_year, iso_week), day[:2])

def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
) -> RetentionPlan:
    """Keep the newest artifact in each of the N newest occupied buckets per tier.

    Tiers are evaluated independently, so an artifact may satisfy several
    tiers and empty calendar periods do not consume slots. Pins and the
    latest-N floor can add keeps without changing bucket representatives.
    Buckets use UTC and weeks start on Monday. Both outputs are newest first,
    with equal timestamps ordered by ascending artifact ID.
    """
    seen_ids: set[str] = set()
    ordered: list[tuple[datetime, Artifact]] = []
    for artifact in artifacts:
        if artifact.id in seen_ids:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        seen_ids.add(artifact.id)
        ordered.append((artifact.timestamp.astimezone(timezone.utc), artifact))

    # Stable sorts keep IDs ascending within equal UTC timestamps.
    ordered.sort(key=lambda item: item[1].id)
    ordered.sort(key=lambda item: item[0], reverse=True)

    protected_ids = {artifact.id for _, artifact in ordered[:policy.min_latest]}
    protected_ids.update(artifact.id for _, artifact in ordered if artifact.pinned)
    keep_ids = protected_ids.copy()

    limits = (policy.hourly, policy.daily, policy.weekly, policy.monthly)
    buckets_seen: tuple[set[tuple[int, ...]], ...] = (set(), set(), set(), set())
    for timestamp, artifact in ordered:
        if all(len(seen) == limit for seen, limit in zip(buckets_seen, limits)):
            break
        for key, seen, limit in zip(_utc_buckets(timestamp), buckets_seen, limits):
            if len(seen) < limit and key not in seen:
                seen.add(key)
                keep_ids.add(artifact.id)

    keep = tuple(artifact for _, artifact in ordered if artifact.id in keep_ids)
    prune = tuple(artifact for _, artifact in ordered if artifact.id not in keep_ids)
    if any(artifact.pinned or artifact.id in protected_ids for artifact in prune):
        raise RuntimeError("retention plan would prune a protected artifact")

    return RetentionPlan(keep, prune, sum(artifact.size_bytes for artifact in prune))
