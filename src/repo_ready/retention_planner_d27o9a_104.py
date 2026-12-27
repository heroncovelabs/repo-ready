"""GFS (hourly/daily/weekly/monthly) retention planning for timestamped artifacts.

``plan_retention`` classifies build artifacts into ``keep`` and ``prune`` sets:

- every artifact marked ``pinned`` is kept, and pinned artifacts do not compete
  for bucket slots;
- the ``min_latest`` newest artifacts are kept even when every count is zero;
- for each granularity, the newest unpinned artifact in each of the most recent
  ``N`` distinct UTC buckets is kept (hour, day, ISO week starting Monday, and
  calendar month).

Timestamps must be timezone-aware; they are normalised to UTC before bucketing,
so bucket boundaries are UTC midnight, UTC hour starts, and so on.  The plan
reports reclaimed bytes (the sum of pruned sizes) and the planner asserts that
no pinned or protected artifact is ever placed in the prune set.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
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
    """How many most-recent buckets of each granularity to keep, plus a latest-N floor."""

    hourly: int = 24
    daily: int = 7
    weekly: int = 4
    monthly: int = 12
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in (*GRANULARITIES, "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning.  ``keep`` and ``prune`` are sorted newest first.

    ``reasons`` maps each kept artifact name to the rules that retained it
    (``"pinned"``, ``"latest"``, or a granularity name).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _bucket_keys(ts: datetime) -> dict[str, tuple[int, ...]]:
    utc = ts.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties so the result is deterministic.
    ordered = sorted(items, key=lambda a: (a.created_at.astimezone(timezone.utc), a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")

    for artifact in ordered[: policy.min_latest]:
        mark(artifact, "latest")

    unpinned = [a for a in ordered if not a.pinned]
    for granularity in GRANULARITIES:
        limit = getattr(policy, granularity)
        if limit == 0:
            continue
        seen: list[tuple[int, ...]] = []
        for artifact in unpinned:
            key = _bucket_keys(artifact.created_at)[granularity]
            if key in seen:
                continue  # a newer artifact already represents this bucket
            seen.append(key)
            if len(seen) > limit:
                break
            mark(artifact, granularity)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)

    protected = {a.name for a in items if a.pinned} | {a.name for a in ordered[: policy.min_latest]}
    violated = protected & {a.name for a in prune}
    if violated:  # pragma: no cover - defensive invariant
        raise AssertionError(f"protected artifacts marked for deletion: {sorted(violated)}")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(rs) for name, rs in reasons.items()},
    )
