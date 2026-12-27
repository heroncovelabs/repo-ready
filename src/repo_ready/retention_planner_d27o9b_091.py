"""GFS (hourly/daily/weekly/monthly) retention planner for build artifacts.

Given timestamped artifacts, :func:`plan_retention` decides which ones to keep
and which to prune.  The grandfather-father-son scheme works per calendar
bucket in UTC:

* ``hourly``  – newest artifact in each of the most recent ``hourly`` hours
  that contain at least one artifact;
* ``daily``   – likewise for UTC calendar days;
* ``weekly``  – likewise for ISO weeks (Monday-start, UTC);
* ``monthly`` – likewise for UTC calendar months.

Independently of those counts, every *pinned* artifact is kept and the
``min_latest`` newest artifacts are kept as a safety floor, even when all
retention counts are zero.  Nothing is deleted based on this module alone:
the plan only classifies artifacts and reports how many bytes pruning would
reclaim.  Timestamps must be timezone-aware; they are normalised to UTC before
bucketing, so the same instant always lands in the same bucket.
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

    ``created_at`` must be timezone-aware; it is stored normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`.

    ``keep_reasons`` maps each kept artifact name to the rules that kept it
    (any of ``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly``,
    ``monthly``).  ``prune`` lists artifacts that may be deleted.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    keep_reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for pruning."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _keep_gfs(
    ordered: list[Artifact], granularity: str, count: int, reasons: dict[str, list[str]]
) -> None:
    """Keep the newest artifact of each of the ``count`` most recent buckets."""
    if count <= 0:
        return
    seen: list[tuple[int, ...]] = []
    for artifact in ordered:  # newest first
        key = _bucket_keys(artifact.created_at)[granularity]
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.append(key)
        reasons.setdefault(artifact.name, []).append(granularity)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.  Ties on timestamp are
    broken by name so the result is deterministic.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.min_latest]:
        reasons.setdefault(artifact.name, []).append("latest")

    for granularity, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        _keep_gfs(ordered, granularity, count, reasons)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)

    protected = {a.name for a in ordered if a.pinned} | {
        a.name for a in ordered[: policy.min_latest]
    }
    if any(a.name in protected for a in prune):  # pragma: no cover - invariant
        raise RuntimeError("retention invariant violated: protected artifact pruned")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        keep_reasons={name: tuple(rs) for name, rs in reasons.items()},
    )
