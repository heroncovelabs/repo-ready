"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a ``keep`` and a ``prune`` set
using grandfather-father-son style rules:

- ``hourly``: the newest artifact in each of the N most recent UTC hours;
- ``daily``: the newest artifact in each of the N most recent UTC days;
- ``weekly``: the newest artifact in each of the N most recent ISO weeks
  (Monday to Sunday, UTC);
- ``monthly``: the newest artifact in each of the N most recent UTC calendar
  months.

On top of that, every artifact named in ``pinned`` and the ``min_latest``
newest artifacts are protected and always kept, even when all retention counts
are zero.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing.  Nothing is deleted here: the plan only reports what could be
removed and how many bytes that would reclaim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable


class RetentionError(ValueError):
    """Raised when artifacts or policy values are invalid."""


@dataclass(frozen=True)
class Artifact:
    """A named build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int = 0


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor; all values must be >= 0."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: keep/prune sets and reclaimable bytes.

    ``protected`` lists the artifacts kept because they are pinned or fall
    inside the latest-N safety floor.  Every entry in ``keep`` and ``prune``
    is sorted newest first.
    """

    keep: tuple[Artifact, ...] = ()
    prune: tuple[Artifact, ...] = ()
    protected: tuple[Artifact, ...] = ()
    reclaimed_bytes: int = field(default=0)


def _utc(artifact: Artifact) -> datetime:
    created = artifact.created_at
    if not isinstance(created, datetime) or created.tzinfo is None or created.utcoffset() is None:
        raise RetentionError(f"artifact {artifact.name!r} has a naive or invalid timestamp")
    return created.astimezone(timezone.utc)


def _bucket_keys(moment: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        "hourly": (moment.year, moment.month, moment.day, moment.hour),
        "daily": (moment.year, moment.month, moment.day),
        "weekly": (iso_year, iso_week),
        "monthly": (moment.year, moment.month),
    }


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``RetentionError`` for negative counts or sizes, duplicate artifact
    names, or naive timestamps.  Pinned names that match no artifact are
    ignored.
    """
    for label, value in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
        ("min_latest", policy.min_latest),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise RetentionError(f"{label} must be a non-negative integer")

    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise RetentionError("artifact names must be unique")
    for artifact in items:
        if not isinstance(artifact.size_bytes, int) or isinstance(artifact.size_bytes, bool) or artifact.size_bytes < 0:
            raise RetentionError(f"artifact {artifact.name!r} has a negative or invalid size")

    # Newest first; name breaks ties so the result is deterministic.
    stamped = sorted(
        ((_utc(artifact), artifact) for artifact in items),
        key=lambda pair: (pair[0], pair[1].name),
        reverse=True,
    )
    pinned_names = set(pinned)

    counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    seen: dict[str, set[tuple[int, ...]]] = {kind: set() for kind in counts}
    kept_names: set[str] = set()

    for index, (moment, artifact) in enumerate(stamped):
        if index < policy.min_latest or artifact.name in pinned_names:
            kept_names.add(artifact.name)
        keys = _bucket_keys(moment)
        for kind, limit in counts.items():
            # Walking newest first, the first artifact seen in a bucket is the
            # newest one in it; only the first ``limit`` buckets are kept.
            if keys[kind] in seen[kind] or len(seen[kind]) >= limit:
                continue
            seen[kind].add(keys[kind])
            kept_names.add(artifact.name)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    protected: list[Artifact] = []
    for index, (_, artifact) in enumerate(stamped):
        if index < policy.min_latest or artifact.name in pinned_names:
            protected.append(artifact)
        if artifact.name in kept_names:
            keep.append(artifact)
        else:
            prune.append(artifact)

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        protected=tuple(protected),
        reclaimed_bytes=sum(artifact.size_bytes for artifact in prune),
    )
