"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into a *keep* and a *prune* set using
grandfather-father-son (GFS) rules:

- ``hourly``: the newest artifact in each of the most recent ``hourly`` UTC
  hours that contain artifacts;
- ``daily``: likewise per UTC calendar day;
- ``weekly``: likewise per ISO week (weeks start on Monday, UTC);
- ``monthly``: likewise per UTC calendar month.

Two protections are applied on top of the counts and can never be overridden:

- artifacts named in ``pinned`` are always kept;
- the ``min_latest`` newest artifacts (the safety floor) are always kept, even
  when every retention count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps raise ``ValueError`` rather than being guessed at.  The plan
reports reclaimed bytes (the sum of sizes of pruned artifacts).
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
    """A named build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; timezone-aware required")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """Per-granularity GFS counts plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, label) < 0:
                raise ValueError(f"{label} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: keep/prune sets, reasons and byte totals."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = ts.isocalendar()
    return {
        "hourly": (ts.year, ts.month, ts.day, ts.hour),
        "daily": (ts.year, ts.month, ts.day),
        "weekly": (iso_year, iso_week),
        "monthly": (ts.year, ts.month),
    }


def _gfs_keep(ordered: list[Artifact], granularity: str, count: int) -> dict[str, str]:
    """Return name -> reason for the newest artifact in each of the last ``count`` buckets."""
    selected: dict[str, str] = {}
    if count <= 0:
        return selected
    seen: set[tuple[int, ...]] = set()
    for artifact in ordered:  # newest first
        key = _bucket_keys(_utc(artifact))[granularity]
        if key in seen:
            continue
        seen.add(key)
        selected[artifact.name] = f"{granularity}"
        if len(seen) >= count:
            break
    return selected


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    pinned: Iterable[str] = (),
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names or naive timestamps.
    Output ordering is newest first, ties broken by name, so results are
    deterministic.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate artifact names")
    pinned_set = frozenset(pinned)

    ordered = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(name: str, reason: str) -> None:
        reasons.setdefault(name, []).append(reason)

    for name in names:
        if name in pinned_set:
            mark(name, "pinned")
    for artifact in ordered[: policy.min_latest]:
        mark(artifact.name, "min_latest")
    for granularity, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        for name in _gfs_keep(ordered, granularity, count):
            mark(name, granularity)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)

    protected = pinned_set | {a.name for a in ordered[: policy.min_latest]}
    if any(a.name in protected for a in prune):  # pragma: no cover - invariant guard
        raise RuntimeError("internal error: protected artifact marked for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={n: tuple(r) for n, r in reasons.items()},
    )
