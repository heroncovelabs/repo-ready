"""GFS-style retention planner for timestamped build artifacts.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son buckets evaluated in UTC:

- hourly:  the newest artifact in each of the most recent ``hourly`` hour buckets;
- daily:   the newest artifact in each of the most recent ``daily`` calendar days;
- weekly:  the newest artifact in each of the most recent ``weekly`` ISO weeks
           (weeks start on Monday);
- monthly: the newest artifact in each of the most recent ``monthly`` months.

Buckets are counted only where artifacts exist, so a gap in builds does not
consume a retention slot.  On top of that, protection always applies:

- every pinned artifact is kept;
- the newest ``min_latest`` artifacts are kept, even when every count is zero.

Protected artifacts are never marked for pruning; ``plan_retention`` checks this
invariant before returning.  ``RetentionPlan.reclaimed_bytes`` is the total size
of the artifacts marked for pruning.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  Ties on timestamp are broken by name so results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionDecision",
    "RetentionPlan",
    "RetentionError",
    "plan_retention",
]


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC internally.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor.

    All counts must be >= 0. A count of zero disables that bucket class, but
    pins and ``min_latest`` still protect artifacts.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 3

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise RetentionError(f"{field_name} must be an integer >= 0")


@dataclass(frozen=True)
class RetentionDecision:
    """Outcome for one artifact, with the reasons it is kept (empty when pruned)."""

    artifact: Artifact
    keep: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``. ``keep`` and ``prune`` are sorted newest first."""

    decisions: tuple[RetentionDecision, ...]
    keep: tuple[Artifact, ...] = field(default=())
    prune: tuple[Artifact, ...] = field(default=())

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of artifacts marked for pruning."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        """Total size of artifacts retained."""
        return sum(a.size_bytes for a in self.keep)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    utc = ts.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(artifacts: list[Artifact] | tuple[Artifact, ...], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    names = [a.name for a in artifacts]
    if len(names) != len(set(names)):
        raise RetentionError("artifact names must be unique")

    ordered = sorted(artifacts, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")

    for a in ordered[: policy.min_latest]:
        reasons[a.name].append("latest")

    limits = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for granularity, limit in limits.items():
        if limit == 0:
            continue
        # ordered is newest first, so the first artifact seen in a bucket is its newest.
        newest_per_bucket: dict[tuple[int, ...], Artifact] = {}
        for a in ordered:
            key = _bucket_keys(a.created_at)[granularity]
            newest_per_bucket.setdefault(key, a)
        # Buckets come out newest first because ordered is newest first.
        for a in list(newest_per_bucket.values())[:limit]:
            reasons[a.name].append(granularity)

    decisions = []
    keep: list[Artifact] = []
    prune: list[Artifact] = []
    for a in ordered:
        r = tuple(reasons[a.name])
        is_kept = bool(r)
        decisions.append(RetentionDecision(artifact=a, keep=is_kept, reasons=r))
        (keep if is_kept else prune).append(a)

    protected = {a.name for a in ordered if a.pinned} | {a.name for a in ordered[: policy.min_latest]}
    marked = {a.name for a in prune}
    if protected & marked:
        raise RetentionError("internal error: protected artifact marked for pruning")

    return RetentionPlan(decisions=tuple(decisions), keep=tuple(keep), prune=tuple(prune))
