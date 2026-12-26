"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son buckets evaluated in UTC:

- ``hourly``: the newest artifact in each of the most recent N distinct hours;
- ``daily``: the newest artifact in each of the most recent N distinct days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks;
- ``monthly``: the newest artifact in each of the most recent N months.

Protected artifacts are never pruned: pinned artifacts, and the ``min_latest``
newest artifacts (a safety floor that applies even when every bucket count is
zero).  Pinned artifacts do not consume bucket slots.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  Non-UTC aware datetimes are converted to UTC before bucketing.
``RetentionPlan.reclaimed_bytes`` is the total size of the prune set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Sequence

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created`` must be timezone-aware. ``size_bytes`` must be non-negative.
    """

    name: str
    created: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created.tzinfo is None or self.created.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the always-kept safety floor.

    All values default to zero except ``min_latest``, which defaults to 1 so the
    newest artifact is never pruned by accident.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are newest-first.

    ``reasons`` maps each kept artifact name to the sorted reasons it is kept
    (e.g. ``"pinned"``, ``"latest"``, ``"hourly"``, ``"daily"``, ``"weekly"``,
    ``"monthly"``).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc)


def _bucket_keys(dt: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = dt.isocalendar()
    return {
        "hourly": (dt.year, dt.month, dt.day, dt.hour),
        "daily": (dt.year, dt.month, dt.day),
        "weekly": (iso_year, iso_week),
        "monthly": (dt.year, dt.month),
    }


def _select_buckets(
    ordered: Sequence[Artifact],
    granularity: str,
    count: int,
    reasons: dict[str, set[str]],
) -> None:
    """Keep the newest artifact of each of the ``count`` most recent buckets."""
    if count <= 0:
        return
    seen: list[tuple[int, ...]] = []
    for artifact in ordered:
        key = _bucket_keys(_utc(artifact.created))[granularity]
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.append(key)
        reasons.setdefault(artifact.name, set()).add(granularity)


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names, since names identify
    artifacts in the reasons map.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")

    # Newest first; name as a deterministic tie-breaker.
    ordered = sorted(items, key=lambda a: (_utc(a.created), a.name), reverse=True)

    reasons: dict[str, set[str]] = {}

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, set()).add("pinned")
    for artifact in ordered[: policy.min_latest]:
        reasons.setdefault(artifact.name, set()).add("latest")

    # Bucket selection considers only unprotected-by-pin artifacts so that
    # pinned items do not consume retention slots.
    unpinned = [a for a in ordered if not a.pinned]
    for granularity, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        _select_buckets(unpinned, granularity, count, reasons)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for artifact in ordered:
        if artifact.name in reasons:
            keep.append(artifact)
        else:
            prune.append(artifact)

    for artifact in prune:
        if artifact.pinned or artifact.name in reasons:  # pragma: no cover - invariant
            raise RuntimeError(f"protected artifact {artifact.name!r} marked for pruning")

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reasons={name: tuple(sorted(r)) for name, r in reasons.items()},
    )
