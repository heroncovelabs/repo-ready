"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into a keep set and a
prune set.  Bucketing is done in UTC: for each tier (hourly, daily, weekly,
monthly) the newest artifact of each of the most recent ``N`` distinct buckets
is kept.  Artifacts that are pinned, and the ``min_latest`` newest artifacts,
are always kept regardless of the tier counts.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  The planner never deletes anything itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware. ``pinned`` artifacts are never pruned.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; timezone-aware required")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size_bytes")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many distinct buckets of each granularity to keep.

    ``min_latest`` is a safety floor: that many newest artifacts are always kept,
    even if every tier count is zero.
    """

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
    """Result of planning. ``keep`` and ``prune`` are sorted newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict, compare=False)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of artifacts marked for deletion."""
        return sum(a.size_bytes for a in self.prune)


def _bucket_keys(ts: datetime) -> dict[str, tuple]:
    utc = ts.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(artifacts: list[Artifact] | tuple[Artifact, ...], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.  Ties on timestamp are
    broken by name so results are deterministic.
    """
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")

    ordered = sorted(artifacts, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def _keep(artifact: Artifact, why: str) -> None:
        reasons.setdefault(artifact.name, []).append(why)

    for artifact in ordered:
        if artifact.pinned:
            _keep(artifact, "pinned")
    for artifact in ordered[: policy.min_latest]:
        _keep(artifact, "min_latest")

    tiers = (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    )
    for tier, count in tiers:
        if count == 0:
            continue
        newest_per_bucket: dict[tuple, Artifact] = {}
        for artifact in ordered:  # newest first, so first hit per bucket is newest
            key = _bucket_keys(artifact.created_at)[tier]
            newest_per_bucket.setdefault(key, artifact)
        selected_keys = sorted(newest_per_bucket, reverse=True)[:count]
        for key in selected_keys:
            _keep(newest_per_bucket[key], tier)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)

    if any(a.pinned for a in prune):  # defensive: pins must never reach deletion
        raise RuntimeError("internal error: pinned artifact marked for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
