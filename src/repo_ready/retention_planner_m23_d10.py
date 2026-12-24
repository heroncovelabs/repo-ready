"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set; it never
touches the filesystem.  An artifact is kept when any of these apply:

- it is pinned;
- it is one of the ``keep_latest`` newest artifacts (the safety floor);
- it is the newest artifact in one of the ``hourly``, ``daily``, ``weekly`` or
  ``monthly`` most recent buckets of that tier.

Buckets are calendar hours, days, ISO weeks (Monday start) and months in UTC.
Only buckets that contain an artifact count towards a tier, so the plan depends
on the inputs alone and never on the current time.  Tiers and protections are
evaluated independently: one artifact may satisfy several, and a pinned or
floor artifact also occupies its tier buckets.  Artifacts with equal timestamps
are ranked by name, ascending.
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
    """Raised when an artifact or policy value is invalid."""


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would lose a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact.

    ``name`` uniquely identifies the artifact.  ``created_at`` must be
    timezone-aware; it is compared and bucketed in UTC.
    """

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
        _check_count("size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each tier keeps, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _check_count(field, getattr(self, field))


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of ``plan_retention``.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` pairs each
    kept name, in ``keep`` order, with its protections in ``REASONS`` order.
    ``reclaimed_bytes`` is the total size of the pruned artifacts.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan.

    Raises ``RetentionError`` when two artifacts share a name.
    """
    ordered = _ordered(artifacts)
    protected = _protections(ordered, policy)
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
    """Check that ``plan`` is safe to apply to ``artifacts`` under ``policy``.

    Raises ``RetentionSafetyError`` if a pinned or protected artifact is marked
    for deletion, if ``keep`` and ``prune`` do not contain every artifact
    exactly once, or if ``reclaimed_bytes`` is wrong.
    """
    ordered = _ordered(artifacts)
    protected = _protections(ordered, policy)
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name}"
            )
    planned = (*plan.keep, *plan.prune)
    by_name = {a.name: a for a in ordered}
    if len(planned) != len(ordered) or {a.name: a for a in planned} != by_name:
        raise RetentionSafetyError("plan does not match the artifacts")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _check_count(field: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionError(f"{field} must be a non-negative integer")


def _ordered(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return the artifacts newest first, rejecting duplicate names."""
    by_name = sorted(artifacts, key=lambda a: a.name)
    for previous, current in zip(by_name, by_name[1:]):
        if previous.name == current.name:
            raise RetentionError(f"duplicate artifact name: {current.name}")
    # The sort is stable, so equal timestamps stay in name order.
    return sorted(by_name, key=lambda a: _utc(a.created_at), reverse=True)


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc)


def _protections(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected name to its reasons; ``ordered`` is newest first."""
    found: dict[str, set[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            found.setdefault(artifact.name, set()).add("pinned")
    for artifact in ordered[: policy.keep_latest]:
        found.setdefault(artifact.name, set()).add("latest")
    for tier, bucket_of in _BUCKETS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(_utc(artifact.created_at))
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, set()).add(tier)
    return {
        name: tuple(reason for reason in REASONS if reason in reasons)
        for name, reasons in found.items()
    }
