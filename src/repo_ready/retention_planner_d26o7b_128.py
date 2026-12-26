"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune``
set using Grandfather-Father-Son buckets:

- ``hourly``  keeps the newest artifact in each of the most recent N UTC hours;
- ``daily``   keeps the newest artifact in each of the most recent N UTC days;
- ``weekly``  keeps the newest artifact in each of the most recent N ISO weeks;
- ``monthly`` keeps the newest artifact in each of the most recent N UTC months.

Independently of those counts, the planner always keeps:

- every artifact marked ``pinned``; and
- the newest ``min_latest`` artifacts (a safety floor, even when all counts are
  zero).

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
The planner never deletes anything itself; it only reports which artifacts
would be pruned and how many bytes that reclaims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Hashable, Iterable


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware. ``size_bytes`` is the on-disk size
    that pruning would reclaim.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and safety floor. All values must be non-negative."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are each sorted newest first. ``reasons`` maps each
    kept artifact name to the sorted tuple of reasons it was kept for
    (``"pinned"``, ``"latest"``, ``"hourly"``, ``"daily"``, ``"weekly"``,
    ``"monthly"``).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _bucket_keys(ts: datetime) -> dict[str, Hashable]:
    utc = ts.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def _gfs_keepers(
    ordered: list[Artifact], level: str, count: int
) -> dict[str, str]:
    """Return {artifact name: level} for the newest artifact in each of the
    ``count`` most recent buckets at ``level``. ``ordered`` is newest first."""
    kept: dict[str, str] = {}
    if count == 0:
        return kept
    seen: set[Hashable] = set()
    for artifact in ordered:
        key = _bucket_keys(artifact.created_at)[level]
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(key)
        kept[artifact.name] = level
    return kept


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    reasons: dict[str, set[str]] = {}

    def add(name: str, reason: str) -> None:
        reasons.setdefault(name, set()).add(reason)

    for artifact in ordered[: policy.min_latest]:
        add(artifact.name, "latest")
    for artifact in ordered:
        if artifact.pinned:
            add(artifact.name, "pinned")
    for level, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        for name, why in _gfs_keepers(ordered, level, count).items():
            add(name, why)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(sorted(r)) for name, r in reasons.items()},
    )
