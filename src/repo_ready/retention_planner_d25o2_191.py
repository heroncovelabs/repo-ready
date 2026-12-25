"""Plan which timestamped build artifacts to keep under a GFS retention policy.

GFS means *grandfather-father-son*: besides the most recent artifacts, keep the
newest artifact of each of the most recent hours, days, ISO weeks and months.

``plan_retention(artifacts, policy)`` takes an iterable of :class:`Artifact`
records and a :class:`RetentionPolicy` and returns a :class:`RetentionPlan`.

Rules, applied to every artifact:

- pinned artifacts are always kept (reason ``pinned``); they do not use up
  any bucket slot;
- the ``latest`` newest artifacts of all records are always kept (reason
  ``latest``), even when every count in the policy is zero;
- among unpinned artifacts, the newest artifact of each of the ``hourly`` most
  recent UTC hours is kept (reason ``hourly``), likewise ``daily`` UTC days,
  ``weekly`` ISO weeks and ``monthly`` UTC months.

Timestamps must be timezone-aware; they are compared in UTC.  Ties on
``created_at`` are broken by ``name`` so the plan is deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]

_BUCKET_LABELS = ("hourly", "daily", "weekly", "monthly")


@dataclass(frozen=True)
class Artifact:
    """A build artifact.

    ``created_at`` must be a timezone-aware ``datetime``; ``size_bytes`` a
    non-negative integer; ``pinned`` a bool.  ``name`` must be a non-empty
    string after stripping whitespace.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"artifact {self.name!r}: created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be non-negative")
        if not isinstance(self.pinned, bool):
            raise TypeError(f"artifact {self.name!r}: pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest: int = 0

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an int")
            if value < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` hold artifact names, newest first.  ``reasons`` maps
    every name to the tuple of rules that kept it (empty for pruned names).
    ``reclaimed_bytes`` is the total size of the pruned artifacts and
    ``kept_bytes`` the total size of the kept ones.
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reasons: Mapping[str, tuple[str, ...]]
    reclaimed_bytes: int
    kept_bytes: int


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_KEY_FUNCTIONS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": _hour_key,
    "daily": _day_key,
    "weekly": _week_key,
    "monthly": _month_key,
}


def _validate_artifacts(artifacts: Iterable[Any]) -> list[Artifact]:
    if isinstance(artifacts, (str, bytes)) or not isinstance(artifacts, Iterable):
        raise TypeError("artifacts must be an iterable of Artifact records")
    records: list[Artifact] = []
    seen: set[str] = set()
    for item in artifacts:
        if not isinstance(item, Artifact):
            raise TypeError("artifacts must contain only Artifact records")
        if item.name in seen:
            raise ValueError(f"duplicate artifact name {item.name!r}")
        seen.add(item.name)
        records.append(item)
    return records


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``TypeError`` for a non-iterable input, non-``Artifact`` records or
    a non-``RetentionPolicy`` policy, and ``ValueError`` for duplicate names.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    records = _validate_artifacts(artifacts)

    # Newest first; ties on the instant are broken by name for determinism.
    ordered = sorted(
        records,
        key=lambda art: (art.created_at.astimezone(timezone.utc), art.name),
        reverse=True,
    )
    reasons: dict[str, list[str]] = {art.name: [] for art in ordered}

    for art in ordered[: policy.latest]:
        reasons[art.name].append("latest")
    for art in ordered:
        if art.pinned:
            reasons[art.name].insert(0, "pinned")

    unpinned = [art for art in ordered if not art.pinned]
    for label in _BUCKET_LABELS:
        budget = getattr(policy, label)
        if budget == 0:
            continue
        key_of = _KEY_FUNCTIONS[label]
        newest_per_bucket: dict[Hashable, Artifact] = {}
        for art in unpinned:
            key = key_of(art.created_at.astimezone(timezone.utc))
            if key not in newest_per_bucket:
                newest_per_bucket[key] = art
        # Dict insertion order follows newest-first iteration, so the first
        # ``budget`` buckets are the most recent ones.
        for art in list(newest_per_bucket.values())[:budget]:
            reasons[art.name].append(label)

    keep: list[str] = []
    prune: list[str] = []
    reclaimed = 0
    kept_bytes = 0
    for art in ordered:
        if reasons[art.name]:
            keep.append(art.name)
            kept_bytes += art.size_bytes
        else:
            prune.append(art.name)
            reclaimed += art.size_bytes

    return RetentionPlan(
        keep=tuple(keep),
        prune=tuple(prune),
        reasons={name: tuple(values) for name, values in reasons.items()},
        reclaimed_bytes=reclaimed,
        kept_bytes=kept_bytes,
    )
