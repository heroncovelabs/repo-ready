"""Plan artifact retention without modifying or deleting any artifacts."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

def _nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")

@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ID within the inventory."""

    artifact_id: str
    timestamp: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id.strip():
            raise ValueError("artifact_id must be a non-blank string")
        if not isinstance(self.timestamp, datetime) or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be a timezone-aware datetime")
        _nonnegative_int("size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise ValueError("pinned must be a boolean")

@dataclass(frozen=True)
class RetentionPolicy:
    """Number of occupied UTC buckets to keep per tier, plus a latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            _nonnegative_int(name, getattr(self, name))

@dataclass(frozen=True)
class RetentionPlan:
    """Disjoint keep and prune groups, listed newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int

def _bucket_keys(utc: datetime) -> tuple[tuple[int, ...], ...]:
    iso = utc.isocalendar()
    return (
        (utc.year, utc.month, utc.day, utc.hour),
        (utc.year, utc.month, utc.day),
        (iso.year, iso.week),
        (utc.year, utc.month),
    )

def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Select the newest artifact in each of the newest occupied buckets.

    Tiers are evaluated independently, so an artifact may satisfy multiple
    tiers. Empty buckets do not count toward quotas. Buckets use the UTC
    calendar and weeks start on Monday. Equal instants are ordered by
    ascending artifact ID. Pinned artifacts and the latest-N floor are added
    to the tier selections and remain protected even when all tiers are off.
    Duplicate IDs are rejected rather than producing an ambiguous prune plan.
    """
    inventory: list[tuple[datetime, Artifact]] = []
    seen_ids: set[str] = set()
    for artifact in artifacts:
        if artifact.artifact_id in seen_ids:
            raise ValueError(f"duplicate artifact_id: {artifact.artifact_id!r}")
        seen_ids.add(artifact.artifact_id)
        inventory.append((artifact.timestamp.astimezone(timezone.utc), artifact))

    # Stable sorts give descending UTC time with ascending ID as the tie-break.
    inventory.sort(key=lambda item: item[1].artifact_id)
    inventory.sort(key=lambda item: item[0], reverse=True)

    protected_ids = {artifact.artifact_id for _, artifact in inventory if artifact.pinned}
    protected_ids.update(
        artifact.artifact_id for _, artifact in inventory[:policy.min_latest]
    )
    keep_ids = protected_ids.copy()
    quotas = (policy.hourly, policy.daily, policy.weekly, policy.monthly)
    buckets: tuple[set[tuple[int, ...]], ...] = (set(), set(), set(), set())
    for utc, artifact in inventory:
        for quota, occupied, key in zip(quotas, buckets, _bucket_keys(utc)):
            if len(occupied) < quota and key not in occupied:
                occupied.add(key)
                keep_ids.add(artifact.artifact_id)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for _, artifact in inventory:
        if artifact.artifact_id in keep_ids:
            keep.append(artifact)
        else:
            prune.append(artifact)

    if any(artifact.pinned or artifact.artifact_id in protected_ids for artifact in prune):
        raise RuntimeError("retention plan would prune a protected artifact")
    return RetentionPlan(tuple(keep), tuple(prune), sum(a.size_bytes for a in prune))
