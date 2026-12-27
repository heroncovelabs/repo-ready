"""Plan which timestamped build artifacts to keep or prune (GFS retention).

``plan_retention`` classifies artifacts into a keep set and a prune set using
grandfather-father-son buckets:

- ``hourly``: newest artifact in each of the most recent UTC hours;
- ``daily``: newest artifact in each of the most recent UTC days;
- ``weekly``: newest artifact in each of the most recent ISO weeks (UTC);
- ``monthly``: newest artifact in each of the most recent UTC months.

Artifacts are always kept when they are pinned, and the ``latest_min`` newest
artifacts are always kept as a safety floor, even when every count is zero.
Timestamps must be timezone-aware; they are compared and bucketed in UTC.
Reclaimed bytes are the sum of sizes of the artifacts marked for pruning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_min: int = 0


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: artifacts to keep, artifacts to prune, bytes freed."""

    keep: tuple[Artifact, ...] = field(default_factory=tuple)
    prune: tuple[Artifact, ...] = field(default_factory=tuple)
    reclaimed_bytes: int = 0


def _bucket_keys(moment: datetime) -> dict[str, tuple]:
    utc = moment.astimezone(timezone.utc)
    iso_year, iso_week, _ = utc.isocalendar()
    return {
        "hourly": (utc.year, utc.month, utc.day, utc.hour),
        "daily": (utc.year, utc.month, utc.day),
        "weekly": (iso_year, iso_week),
        "monthly": (utc.year, utc.month),
    }


def _validate(artifacts: list[Artifact], policy: RetentionPolicy) -> None:
    for label in ("hourly", "daily", "weekly", "monthly", "latest_min"):
        value = getattr(policy, label)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"policy.{label} must be an int")
        if value < 0:
            raise ValueError(f"policy.{label} must be >= 0")
    for artifact in artifacts:
        moment = artifact.created_at
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(
                f"artifact {artifact.name!r} has a naive timestamp; "
                "timezone-aware datetimes are required"
            )
        if isinstance(artifact.size_bytes, bool) or not isinstance(
            artifact.size_bytes, int
        ):
            raise TypeError(f"artifact {artifact.name!r} size_bytes must be an int")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be >= 0")


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``TypeError``/``ValueError`` for invalid counts, sizes, or naive
    timestamps. Pinned artifacts and the ``latest_min`` newest artifacts are
    never placed in the prune set.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    _validate(items, policy)

    # Newest first; ties broken by name so the plan is deterministic.
    order = sorted(
        range(len(items)),
        key=lambda i: (items[i].created_at.astimezone(timezone.utc), items[i].name),
        reverse=True,
    )

    kept: set[int] = set()
    for i in order:
        if items[i].pinned:
            kept.add(i)
    kept.update(order[: policy.latest_min])

    granularities = {
        "hourly": policy.hourly,
        "daily": policy.daily,
        "weekly": policy.weekly,
        "monthly": policy.monthly,
    }
    for label, count in granularities.items():
        if count == 0:
            continue
        seen: set[tuple] = set()
        for i in order:
            if len(seen) >= count:
                break
            key = _bucket_keys(items[i].created_at)[label]
            if key not in seen:
                seen.add(key)
                kept.add(i)

    keep = tuple(items[i] for i in order if i in kept)
    prune = tuple(items[i] for i in order if i not in kept)

    for artifact in prune:
        if artifact.pinned:  # pragma: no cover - invariant guard
            raise RuntimeError(f"pinned artifact {artifact.name!r} marked for pruning")

    reclaimed = sum(artifact.size_bytes for artifact in prune)
    return RetentionPlan(keep=keep, prune=prune, reclaimed_bytes=reclaimed)
