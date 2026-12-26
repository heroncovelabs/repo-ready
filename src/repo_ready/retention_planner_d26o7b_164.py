"""Plan which timestamped build artifacts to keep or prune (GFS retention).

``plan_retention`` classifies artifacts into a *keep* set and a *prune* set
using grandfather-father-son style rules:

- ``hourly``  keeps the newest artifact in each of the most recent N UTC hours
  that contain at least one artifact;
- ``daily``   the same, bucketed by UTC calendar day;
- ``weekly``  the same, bucketed by ISO week (Monday start, UTC);
- ``monthly`` the same, bucketed by UTC calendar month.

On top of that, two protections always apply and are never pruned:

- artifacts marked ``pinned``;
- the ``min_latest`` newest artifacts (a safety floor), even when every
  retention count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing,
so the same instant expressed in different offsets lands in the same bucket.
Naive datetimes are rejected rather than guessed at.  Reclaimed bytes are the
sum of ``size_bytes`` over the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionError",
    "plan_retention",
]


class RetentionError(ValueError):
    """Raised for invalid artifacts, policies, or an internal safety violation."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, and the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning. ``keep`` and ``prune`` are sorted by (time, name)."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        """Total bytes freed by deleting the prune set."""
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        """Total bytes remaining after the prune set is deleted."""
        return sum(a.size_bytes for a in self.keep)


def _utc_hour(dt: datetime) -> tuple[int, int, int, int]:
    return (dt.year, dt.month, dt.day, dt.hour)


def _utc_day(dt: datetime) -> tuple[int, int, int]:
    return (dt.year, dt.month, dt.day)


def _iso_week(dt: datetime) -> tuple[int, int]:
    iso = dt.isocalendar()
    return (iso[0], iso[1])


def _utc_month(dt: datetime) -> tuple[int, int]:
    return (dt.year, dt.month)


_GRANULARITIES: tuple[tuple[str, str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", "hourly", _utc_hour),
    ("daily", "daily", _utc_day),
    ("weekly", "weekly", _iso_week),
    ("monthly", "monthly", _utc_month),
)


def _validate_policy(policy: RetentionPolicy) -> None:
    for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        value = getattr(policy, label)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise RetentionError(f"policy.{label} must be a non-negative integer")


def _validate_artifacts(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for a in items:
        if not isinstance(a.name, str) or not a.name:
            raise RetentionError("artifact name must be a non-empty string")
        if a.name in seen:
            raise RetentionError(f"duplicate artifact name: {a.name!r}")
        seen.add(a.name)
        if not isinstance(a.created_at, datetime) or a.created_at.tzinfo is None \
                or a.created_at.utcoffset() is None:
            raise RetentionError(
                f"artifact {a.name!r} needs a timezone-aware created_at"
            )
        if not isinstance(a.size_bytes, int) or isinstance(a.size_bytes, bool) \
                or a.size_bytes < 0:
            raise RetentionError(f"artifact {a.name!r} size_bytes must be >= 0")
    return items


def _select_buckets(
    ordered: list[tuple[Artifact, datetime]],
    count: int,
    key: Callable[[datetime], tuple[int, ...]],
) -> dict[str, str]:
    """Return {artifact name: reason} for the newest artifact of each of the
    ``count`` most recent buckets that contain artifacts.

    ``ordered`` must be sorted newest first, with UTC-normalised datetimes.
    """
    chosen: dict[str, str] = {}
    if count <= 0:
        return chosen
    buckets: list[tuple[int, ...]] = []
    for artifact, utc_dt in ordered:
        bucket = key(utc_dt)
        if bucket in buckets:
            continue
        if len(buckets) >= count:
            break
        buckets.append(bucket)
        chosen[artifact.name] = bucket_label(bucket)
    return chosen


def bucket_label(bucket: tuple[int, ...]) -> str:
    return "-".join(f"{part:02d}" if i else str(part) for i, part in enumerate(bucket))


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``RetentionError`` for invalid input.  The returned plan is checked
    so that no pinned or latest-N protected artifact appears in ``prune``.
    """
    policy = policy or RetentionPolicy()
    _validate_policy(policy)
    items = _validate_artifacts(artifacts)

    utc = timezone.utc
    normalised = {a.name: a.created_at.astimezone(utc) for a in items}
    newest_first = sorted(items, key=lambda a: (normalised[a.name], a.name), reverse=True)
    ordered = [(a, normalised[a.name]) for a in newest_first]

    reasons: dict[str, list[str]] = {}

    protected_names: set[str] = set()
    for a in newest_first:
        if a.pinned:
            protected_names.add(a.name)
            reasons.setdefault(a.name, []).append("pinned")
    for a in newest_first[: policy.min_latest]:
        protected_names.add(a.name)
        reasons.setdefault(a.name, []).append("latest")

    for label, _, key in _GRANULARITIES:
        count = getattr(policy, label)
        for name, bucket in _select_buckets(ordered, count, key).items():
            reasons.setdefault(name, []).append(f"{label}:{bucket}")

    keep_names = set(reasons)
    keep = tuple(a for a in reversed(newest_first) if a.name in keep_names)
    prune = tuple(a for a in reversed(newest_first) if a.name not in keep_names)
    protected = tuple(a for a in keep if a.name in protected_names)

    for a in prune:
        if a.pinned or a.name in protected_names:
            raise RetentionError(f"internal error: protected artifact {a.name!r} marked for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        protected=protected,
        reasons={name: tuple(sorted(rs)) for name, rs in reasons.items()},
    )
