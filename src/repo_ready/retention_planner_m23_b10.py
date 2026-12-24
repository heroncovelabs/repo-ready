"""Plan GFS (hourly/daily/weekly/monthly) retention of build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set.  Nothing is
deleted; the result is only a plan.  An artifact is kept when any of these hold:

- it is pinned;
- it is among the ``keep_latest`` newest artifacts (the safety floor, which
  applies even when every GFS count is zero);
- it is the newest artifact in one of the ``hourly``, ``daily``, ``weekly`` or
  ``monthly`` most recent buckets of that granularity.

Buckets are computed in UTC (weeks are ISO 8601 weeks, starting on Monday).
Only buckets that contain at least one artifact count towards a limit, so the
plan depends solely on the inputs and never on the current time.  Pinned
artifacts take part in the floor and bucket selection like any other artifact.
Artifacts with equal timestamps are ordered by name, ascending, and the first
in that order is treated as the newest.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda t: (t.year, t.month, t.day, t.hour)),
    ("daily", lambda t: (t.year, t.month, t.day)),
    ("weekly", lambda t: tuple(t.isocalendar())[:2]),
    ("monthly", lambda t: (t.year, t.month)),
)


class RetentionError(ValueError):
    """Base class for retention planning errors."""


class InvalidArtifactError(RetentionError):
    """Raised when an artifact is malformed or its name is not unique."""


class InvalidPolicyError(RetentionError):
    """Raised when a retention count is not a non-negative integer."""


class SafetyViolationError(RetentionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact.

    ``created_at`` must be timezone-aware; any offset is accepted and converted
    to UTC for ordering and bucketing.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise InvalidArtifactError("name must be a non-empty string")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.utcoffset() is None
        ):
            raise InvalidArtifactError("created_at must be a timezone-aware datetime")
        if not _is_count(self.size_bytes):
            raise InvalidArtifactError("size_bytes must be a non-negative integer")
        if not isinstance(self.pinned, bool):
            raise InvalidArtifactError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if not _is_count(getattr(self, field)):
                raise InvalidPolicyError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of ``plan_retention``.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` pairs each
    kept artifact name, in ``keep`` order, with the entries of ``REASONS`` that
    protect it.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int
    retained_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    The returned plan has already passed ``verify_plan``.
    """
    ordered = _newest_first(artifacts)
    protected = _protections(ordered, policy)
    keep = tuple(a for a in ordered if a.name in protected)
    prune = tuple(a for a in ordered if a.name not in protected)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons=tuple((a.name, protected[a.name]) for a in keep),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        retained_bytes=sum(a.size_bytes for a in keep),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to execute for ``artifacts`` under ``policy``.

    Raises ``SafetyViolationError`` if a pinned or otherwise protected artifact
    is marked for deletion, if ``keep`` and ``prune`` do not contain each input
    artifact exactly once, or if either byte total is wrong.
    """
    ordered = _newest_first(artifacts)
    protected = _protections(ordered, policy)
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise SafetyViolationError(
                f"protected artifact marked for deletion: {artifact.name}"
            )
    planned = _newest_first_unchecked((*plan.keep, *plan.prune))
    if planned != ordered:
        raise SafetyViolationError("plan does not match the input artifacts")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise SafetyViolationError("reclaimed_bytes does not match the prune set")
    if plan.retained_bytes != sum(a.size_bytes for a in plan.keep):
        raise SafetyViolationError("retained_bytes does not match the keep set")


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _utc(artifact: Artifact) -> datetime:
    try:
        return artifact.created_at.astimezone(timezone.utc)
    except OverflowError as exc:
        raise InvalidArtifactError(
            f"created_at is out of range in UTC: {artifact.name}"
        ) from exc


def _newest_first_unchecked(artifacts: Iterable[Artifact]) -> list[Artifact]:
    by_name = sorted(artifacts, key=lambda a: a.name)
    # The sort is stable, so equal timestamps stay in ascending name order.
    return sorted(by_name, key=_utc, reverse=True)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    ordered = _newest_first_unchecked(artifacts)
    seen: set[str] = set()
    for artifact in ordered:
        if artifact.name in seen:
            raise InvalidArtifactError(f"duplicate artifact name: {artifact.name}")
        seen.add(artifact.name)
    return ordered


def _protections(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact name to its reasons, in ``REASONS`` order."""
    found: dict[str, list[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            found.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        found.setdefault(artifact.name, []).append("latest")
    for reason, bucket_of in _BUCKETS:
        limit = getattr(policy, reason)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                found.setdefault(artifact.name, []).append(reason)
    return {name: tuple(reasons) for name, reasons in found.items()}
