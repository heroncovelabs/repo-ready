"""GFS (hourly/daily/weekly/monthly) retention planner for timestamped artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set.

Retention rules, applied in order:

1. Pinned artifacts are always kept.
2. The ``min_latest`` newest artifacts are always kept (safety floor), even
   when every retention count is zero.
3. Grandfather-father-son buckets: for each of the hourly, daily, weekly and
   monthly granularities, the newest artifact in each of the most recent
   ``N`` distinct buckets is kept.  Buckets are calendar buckets in UTC:
   an hour is ``YYYY-MM-DD HH``, a day is a UTC date, a week is an ISO
   week (Monday-based), and a month is a UTC calendar month.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected.  Reclaimed bytes are the sum of sizes of pruned
artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Mapping

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionError",
    "plan_retention",
]


class RetentionError(ValueError):
    """Raised for malformed artifacts, timestamps or policy values."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is stored normalised to UTC.
    ``size_bytes`` must be a non-negative integer.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RetentionError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise RetentionError(f"artifact {self.name!r}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionError(
                f"artifact {self.name!r}: created_at must be timezone-aware"
            )
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"artifact {self.name!r}: size_bytes must be an integer")
        if self.size_bytes < 0:
            raise RetentionError(f"artifact {self.name!r}: size_bytes must be >= 0")
        if not isinstance(self.pinned, bool):
            raise RetentionError(f"artifact {self.name!r}: pinned must be a bool")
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
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, label)
            if isinstance(value, bool) or not isinstance(value, int):
                raise RetentionError(f"{label} must be an integer")
            if value < 0:
                raise RetentionError(f"{label} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted by ``created_at`` (newest first) then
    name.  ``reclaimed_bytes`` is the total size of ``prune``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    protected: tuple[str, ...] = field(default=())


def _bucket_keys(moment: datetime, granularity: str) -> str:
    if granularity == "hourly":
        return moment.strftime("%Y-%m-%d %H")
    if granularity == "daily":
        return moment.strftime("%Y-%m-%d")
    if granularity == "weekly":
        iso = moment.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"
    if granularity == "monthly":
        return moment.strftime("%Y-%m")
    raise RetentionError(f"unknown granularity {granularity!r}")


def _newest_per_bucket(
    ordered: list[Artifact], granularity: str, count: int
) -> set[str]:
    """Names of the newest artifact in each of the ``count`` newest buckets."""
    selected: set[str] = set()
    if count <= 0:
        return selected
    seen_buckets: list[str] = []
    for artifact in ordered:  # newest first
        key = _bucket_keys(artifact.created_at, granularity)
        if key in seen_buckets:
            continue
        seen_buckets.append(key)
        selected.add(artifact.name)
        if len(seen_buckets) >= count:
            break
    return selected


def plan_retention(
    artifacts: Iterable[Artifact | Mapping[str, object]],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify artifacts into keep and prune sets under a GFS policy.

    Accepts ``Artifact`` instances or mappings with ``name``, ``created_at``
    and optional ``size_bytes``/``pinned`` keys.  Duplicate names are
    rejected.  An empty input yields an empty plan.
    """
    if policy is None:
        policy = RetentionPolicy()
    if not isinstance(policy, RetentionPolicy):
        raise RetentionError("policy must be a RetentionPolicy")

    items: list[Artifact] = []
    for raw in artifacts:
        if isinstance(raw, Artifact):
            items.append(raw)
        elif isinstance(raw, Mapping):
            if "name" not in raw or "created_at" not in raw:
                raise RetentionError("artifact mapping needs 'name' and 'created_at'")
            items.append(
                Artifact(
                    name=raw["name"],  # type: ignore[arg-type]
                    created_at=raw["created_at"],  # type: ignore[arg-type]
                    size_bytes=raw.get("size_bytes", 0),  # type: ignore[arg-type]
                    pinned=raw.get("pinned", False),  # type: ignore[arg-type]
                )
            )
        else:
            raise RetentionError("artifacts must be Artifact instances or mappings")

    names = [a.name for a in items]
    if len(names) != len(set(names)):
        raise RetentionError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)

    protected: set[str] = {a.name for a in ordered if a.pinned}
    protected |= {a.name for a in ordered[: policy.min_latest]}
    for granularity, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        protected |= _newest_per_bucket(ordered, granularity, count)

    keep = tuple(a for a in ordered if a.name in protected)
    prune = tuple(a for a in ordered if a.name not in protected)
    reclaimed = sum(a.size_bytes for a in prune)
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=reclaimed,
        protected=tuple(sorted(protected)),
    )
