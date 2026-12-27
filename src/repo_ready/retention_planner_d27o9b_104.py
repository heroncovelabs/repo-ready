"""Grandfather-father-son retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a ``keep`` set and a ``prune``
set.  Retention follows the GFS scheme in UTC:

- hourly: the newest artifact in each of the ``hourly`` most recent UTC hours
  that contain artifacts;
- daily / weekly / monthly: the same, bucketed by UTC calendar day, ISO week
  (Monday start) and calendar month.

Independently of the counts, the newest ``latest_n`` artifacts are always
kept, and every pinned artifact is always kept.  Planning never deletes
anything; it only reports which artifacts may be pruned and how many bytes
that reclaims.  Timestamps must be timezone-aware; they are normalised to UTC.
"""

from __future__ import annotations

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
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    timestamp: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.timestamp, datetime):
            raise ValueError(f"artifact {self.name!r}: timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: timestamp must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        # Normalise to UTC so bucket arithmetic is always in UTC.
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts. Zero disables a tier; ``latest_n`` is a hard floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_n: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_n"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of planning: disjoint ``keep`` and ``prune`` name tuples."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    kept_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict, compare=False)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    """Return the UTC bucket identifier of ``ts`` for each GFS tier."""
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _select_tier(
    ordered: list[Artifact], tier: str, count: int
) -> dict[str, str]:
    """Map artifact name -> tier for the newest artifact of each recent bucket."""
    selected: dict[str, str] = {}
    if count == 0:
        return selected
    newest_per_bucket: dict[tuple[int, ...], Artifact] = {}
    for artifact in ordered:  # newest first
        key = _bucket_keys(artifact.timestamp)[tier]
        newest_per_bucket.setdefault(key, artifact)
    # Buckets are ordered by recency of their newest artifact.
    for artifact in list(newest_per_bucket.values())[:count]:
        selected[artifact.name] = tier
    return selected


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Pinned artifacts and the newest ``policy.latest_n`` artifacts are always
    kept, even when every tier count is zero.  Artifact names must be unique.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so the plan is deterministic.
    ordered = sorted(items, key=lambda a: (a.timestamp, a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact.name, "pinned")
    for artifact in ordered[: policy.latest_n]:
        mark(artifact.name, "latest")
    for tier in ("hourly", "daily", "weekly", "monthly"):
        for name, _ in _select_tier(ordered, tier, getattr(policy, tier)).items():
            mark(name, tier)

    keep_names = set(reasons)
    keep = tuple(a.name for a in ordered if a.name in keep_names)
    prune_items = [a for a in ordered if a.name not in keep_names]
    prune = tuple(a.name for a in prune_items)
    reclaimed = sum(a.size_bytes for a in prune_items)
    kept_bytes = sum(a.size_bytes for a in ordered if a.name in keep_names)

    protected = {a.name for a in items if a.pinned} | {
        a.name for a in ordered[: policy.latest_n]
    }
    if protected & set(prune):  # defensive: must never happen
        raise RuntimeError("protected artifact selected for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed,
        kept_bytes=kept_bytes,
        reasons={name: tuple(rs) for name, rs in reasons.items()},
    )
