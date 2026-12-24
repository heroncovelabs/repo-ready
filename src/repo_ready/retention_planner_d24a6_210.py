"""Plan grandfather-father-son (GFS) retention of timestamped build artifacts.

``plan_retention`` splits an artifact inventory into keep and prune sets without
touching any file.  An artifact is protected, and therefore kept, when any of
these apply:

- it is pinned;
- it is one of the ``keep_latest`` newest artifacts (the safety floor, which
  holds even when every bucket count is zero);
- it is the newest artifact in one of the ``hourly``, ``daily``, ``weekly`` or
  ``monthly`` most recent buckets of that size.

Buckets are calendar periods in UTC (weeks are ISO 8601 weeks, starting on
Monday).  Only buckets that contain an artifact are counted, so no current time
is needed and gaps between builds do not use up a count.  Pinned and floor
artifacts take part in bucketing like any other.  Timestamps must be
timezone-aware; other offsets are converted to UTC.  Artifacts with equal
timestamps are ordered by name, the first name being treated as newest.

Every plan is checked by ``verify_plan`` before it is returned.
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
    """Raised when an artifact, a policy or an inventory is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``name`` is its unique identity in an inventory."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("name must be a non-empty string")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.utcoffset() is None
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
    """How many buckets of each size to keep, plus the latest-N safety floor."""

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
    """The outcome of ``plan_retention``.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` pairs each kept
    name, in ``keep`` order, with why it is protected, ordered as ``REASONS``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int
    retained_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = _newest_first(artifacts)
    protected = _protection_reasons(ordered, policy)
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
    """Raise ``RetentionSafetyError`` unless ``plan`` is safe to carry out.

    The plan must list every inventory artifact exactly once and unchanged,
    prune nothing that is pinned or protected by ``policy``, and report byte
    totals that match its keep and prune sets.
    """
    ordered = _newest_first(artifacts)
    inventory = {a.name: a for a in ordered}
    planned = (*plan.keep, *plan.prune)
    if len(planned) != len(inventory) or {a.name: a for a in planned} != inventory:
        raise RetentionSafetyError("plan does not match the artifact inventory")
    protected = _protection_reasons(ordered, policy)
    unsafe = sorted(a.name for a in plan.prune if a.name in protected)
    if unsafe:
        raise RetentionSafetyError(
            f"plan prunes protected artifacts: {', '.join(unsafe)}"
        )
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")
    if plan.retained_bytes != sum(a.size_bytes for a in plan.keep):
        raise RetentionSafetyError("retained_bytes does not match the keep set")


def _require_count(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Sort by UTC time, newest first, then by name; reject duplicate names."""
    by_name = sorted(artifacts, key=lambda a: a.name)
    for previous, current in zip(by_name, by_name[1:]):
        if previous.name == current.name:
            raise RetentionError(f"duplicate artifact name: {current.name}")
    # A stable sort keeps the name order among equal timestamps.
    # Compare in UTC: datetimes sharing a tzinfo compare by wall clock, ignoring fold.
    return sorted(
        by_name, key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True
    )


def _protection_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected name to its reasons; ``ordered`` is newest first."""
    found: dict[str, list[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            found.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        found.setdefault(artifact.name, []).append("latest")
    for reason, bucket_of in _BUCKETS:
        limit = getattr(policy, reason)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, []).append(reason)
    return {name: tuple(reasons) for name, reasons in found.items()}
