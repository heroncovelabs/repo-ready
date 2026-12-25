"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  For each granularity (hourly, daily, weekly, monthly) the newest
artifact in each of the ``N`` most recent non-empty buckets is kept.  Buckets
are computed in UTC; weeks follow ISO-8601 (Monday to Sunday).

Two safety rules apply regardless of the GFS counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept.

Before the plan is returned it is verified that no pinned or protected
artifact ended up in the prune set.  ``reclaimed_bytes`` is the total size of
the pruned artifacts.  Equal input always yields an identical plan regardless
of input order.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


# Bucket key functions; each receives a UTC-normalized timestamp.
_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: tuple(ts.isocalendar())[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}

_PROTECTED_REASONS = frozenset({"pinned", "latest"})


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use timezone-aware datetimes")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size_bytes {size!r}")


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    newest_first = sorted(artifacts, key=lambda a: (_utc(a), a.name), reverse=True)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in newest_first}

    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for granularity, bucket_of in _BUCKETS.items():
        limit = getattr(policy, granularity)
        filled: set[Hashable] = set()
        for artifact in newest_first:
            if len(filled) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in filled:
                filled.add(bucket)
                reasons[artifact.name].append(granularity)

    keep = tuple(a for a in newest_first if reasons[a.name])
    prune = tuple(a for a in newest_first if not reasons[a.name])
    _verify_safe(prune, reasons)
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )


def _verify_safe(prune: Sequence[Artifact], reasons: dict[str, list[str]]) -> None:
    for artifact in prune:
        if artifact.pinned or _PROTECTED_REASONS.intersection(reasons[artifact.name]):
            raise RuntimeError(f"refusing to prune protected artifact {artifact.name!r}")
