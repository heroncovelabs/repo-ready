"""Plan grandfather-father-son (GFS) retention of timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set.  It only
plans: nothing is read from or deleted on disk, and no clock is consulted.

An artifact is kept when at least one of these reasons applies:

- ``pinned``: it is marked ``pinned``;
- ``latest``: it is among the newest ``keep_latest`` artifacts;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact in one
  of the newest N non-empty UTC buckets of that tier.

Weeks are ISO weeks (Monday to Sunday).  Tiers are evaluated independently, so
one artifact may satisfy several reasons, and pinned artifacts take part in the
floor and the buckets like any other.  Artifacts are ordered newest first, with
equal timestamps ordered by name, so the same inputs always give the same plan.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", lambda t: (t.year, t.month, t.day, t.hour)),
    ("daily", lambda t: (t.year, t.month, t.day)),
    ("weekly", lambda t: tuple(t.isocalendar())[:2]),
    ("monthly", lambda t: (t.year, t.month)),
)


class RetentionError(ValueError):
    """Raised when an artifact or a retention policy is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact.

    ``name`` identifies the artifact and ``created_at`` must be timezone-aware;
    any offset is accepted and bucketed by its UTC equivalent.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime) or (
            self.created_at.utcoffset() is None
        ):
            raise RetentionError("created_at must be a timezone-aware datetime")
        try:
            self.created_at.astimezone(timezone.utc)
        except OverflowError as exc:
            raise RetentionError("created_at is out of range in UTC") from exc
        _require_count(self.size_bytes, "size_bytes")
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _require_count(getattr(self, field), field)


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of planning.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` pairs each
    kept name, in ``keep`` order, with its reasons in ``REASONS`` order.
    ``reclaimed_bytes`` is the total size of the pruned artifacts.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and verify the resulting plan."""
    ordered = _ordered(artifacts)
    protected = _protected(ordered, policy)
    keep = tuple(a for a in ordered if a.name in protected)
    prune = tuple(a for a in ordered if a.name not in protected)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons=tuple((a.name, protected[a.name]) for a in keep),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check ``plan`` against the artifacts and policy it claims to satisfy.

    Raises ``RetentionSafetyError`` if a pinned or otherwise protected artifact
    is marked for deletion, if ``keep`` and ``prune`` do not contain every
    artifact exactly once, or if ``reclaimed_bytes`` is wrong.
    """
    ordered = _ordered(artifacts)
    protected = _protected(ordered, policy)
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name!r}"
            )
    planned = sorted((*plan.keep, *plan.prune), key=lambda a: a.name)
    if planned != sorted(ordered, key=lambda a: a.name):
        raise RetentionSafetyError("plan does not cover each artifact exactly once")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


def _ordered(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return artifacts newest first (ties by name), rejecting duplicate names."""
    by_name: dict[str, Artifact] = {}
    for artifact in artifacts:
        if artifact.name in by_name:
            raise RetentionError(f"duplicate artifact name: {artifact.name!r}")
        by_name[artifact.name] = artifact
    ordered = sorted(by_name.values(), key=lambda a: a.name)
    # The sort is stable, so equal timestamps stay in name order.
    ordered.sort(key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True)
    return ordered


def _protected(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact name to its reasons."""
    found: dict[str, set[str]] = {}
    for index, artifact in enumerate(ordered):
        if artifact.pinned:
            found.setdefault(artifact.name, set()).add("pinned")
        if index < policy.keep_latest:
            found.setdefault(artifact.name, set()).add("latest")

    for tier, bucket_of in _BUCKETS:
        limit = getattr(policy, tier)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, set()).add(tier)

    return {
        name: tuple(reason for reason in REASONS if reason in reasons)
        for name, reasons in found.items()
    }
