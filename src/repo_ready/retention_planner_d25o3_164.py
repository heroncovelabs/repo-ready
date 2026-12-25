"""GFS artifact retention planner with safety-pin protection.

Given timestamped build artifacts, :func:`plan_retention` classifies each one
as either kept or prunable under a grandfather-father-son policy:

* ``hourly``  - newest artifact in each of the N most recent UTC hours,
* ``daily``   - newest artifact in each of the N most recent UTC days,
* ``weekly``  - newest artifact in each of the N most recent ISO weeks,
* ``monthly`` - newest artifact in each of the N most recent UTC months.

On top of that, two protections always apply regardless of the counts:

* pinned artifacts (``Artifact.pinned`` or a name listed in ``pins``), and
* a latest-N safety floor (``RetentionPolicy.min_latest``) that keeps the N
  newest artifacts overall.

The planner is pure: it never touches the filesystem and never deletes
anything.  Callers decide what to do with ``RetentionPlan.prune``.  Timestamps
must be timezone-aware; they are normalised to UTC before bucketing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware.  ``size_bytes`` is the on-disk size
    used for byte reclamation accounting.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise ValueError(f"artifact {self.name!r}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")
        if not isinstance(self.pinned, bool):
            raise ValueError(f"artifact {self.name!r}: pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per GFS tier plus the latest-N safety floor.

    A count of ``0`` disables that tier.  ``min_latest`` keeps the newest N
    artifacts even when every tier count is zero.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each
    kept artifact name to the list of rules that retained it (``"pinned"``,
    ``"latest"``, ``"hourly"``, ``"daily"``, ``"weekly"``, ``"monthly"``).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        """Total size of the artifacts retained."""
        return sum(a.size_bytes for a in self.keep)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    """Return the calendar bucket identifiers of a UTC timestamp per tier."""
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pins: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    ``pins`` is a collection of artifact names to protect in addition to any
    artifact with ``pinned=True``.  Pinned artifacts and the ``min_latest``
    newest artifacts are always kept.  Artifact names must be unique.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    pin_set = set(pins)

    # Normalise to UTC and order newest first; name breaks ties deterministically.
    normalised = [
        (a, a.created_at.astimezone(timezone.utc)) for a in items
    ]
    normalised.sort(key=lambda pair: (pair[1], pair[0].name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, [])
        if reason not in reasons[artifact.name]:
            reasons[artifact.name].append(reason)

    for artifact, _ in normalised[: policy.min_latest]:
        mark(artifact, "latest")
    for artifact in items:
        if artifact.pinned or artifact.name in pin_set:
            mark(artifact, "pinned")

    tier_counts = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for tier, count in tier_counts.items():
        if count == 0:
            continue
        selected_buckets: list[tuple[int, ...]] = []
        for artifact, ts in normalised:  # newest first
            key = _bucket_keys(ts)[tier]
            if key in selected_buckets:
                continue
            if len(selected_buckets) >= count:
                break
            selected_buckets.append(key)
            mark(artifact, tier)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for artifact, _ in normalised:
        if artifact.name in reasons:
            keep.append(artifact)
        else:
            prune.append(artifact)

    # Safety invariant: nothing protected may ever be marked for deletion.
    for artifact in prune:
        if artifact.pinned or artifact.name in pin_set:
            raise RuntimeError(f"internal error: pinned artifact {artifact.name!r} pruned")

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reasons={name: tuple(rs) for name, rs in reasons.items()},
    )
