"""Plan grandfather-father-son (GFS) retention of timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets without touching
any storage.  An artifact is kept when at least one of these applies:

- ``pinned``: it is safety-pinned;
- ``latest``: it is among the ``min_latest`` newest artifacts (safety floor);
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact of one
  of the most recent N buckets of that tier.

Buckets are calendar hours, days, ISO weeks (Monday start) and months in UTC.
Only buckets that contain an artifact count towards N, and N is measured from
the artifacts themselves, never from the clock.  Pinned artifacts take part in
the floor and the buckets like any other.  Artifacts are ordered newest first,
with equal timestamps ordered by name, so the same inputs in any order always
produce an identical ``RetentionPlan``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

TIERS = ("hourly", "daily", "weekly", "monthly")
REASONS = ("pinned", "latest", *TIERS)


class RetentionError(ValueError):
    """Raised when an artifact or a retention policy is invalid."""


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("artifact name must be a non-empty string")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.utcoffset() is None
        ):
            raise RetentionError("created_at must be a timezone-aware datetime")
        try:
            self.created_at.astimezone(timezone.utc)
        except OverflowError as exc:
            raise RetentionError("created_at is out of range in UTC") from exc
        if not _is_count(self.size_bytes):
            raise RetentionError("size_bytes must be a non-negative integer")
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*TIERS, "min_latest"):
            if not _is_count(getattr(self, field)):
                raise RetentionError(f"{field} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of planning; every tuple is ordered newest first.

    ``reasons`` pairs each kept artifact name with why it is kept, listed in
    ``REASONS`` order.  ``reclaimed_bytes`` is the total size of ``prune``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``RetentionError`` when two artifacts share a name.
    """
    ordered = _newest_first(artifacts)
    protected = _protection_reasons(ordered, policy)
    prune = tuple(a for a in ordered if a.name not in protected)
    keep = tuple(a for a in ordered if a.name in protected)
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
    """Check that ``plan`` is safe to execute against ``artifacts``.

    Raises ``RetentionSafetyError`` if a pinned or otherwise protected artifact
    is marked for deletion, if ``keep`` and ``prune`` do not cover each artifact
    exactly once, or if ``reclaimed_bytes`` does not match ``prune``.
    """
    ordered = _newest_first(artifacts)
    protected = _protection_reasons(ordered, policy)
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name}"
            )
    planned = (*plan.keep, *plan.prune)
    by_name = {a.name: a for a in ordered}
    if len(planned) != len(ordered) or {a.name: a for a in planned} != by_name:
        raise RetentionSafetyError("plan does not cover each artifact exactly once")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return the artifacts newest first, rejecting duplicate names."""
    by_name = sorted(artifacts, key=lambda a: a.name)
    for previous, current in zip(by_name, by_name[1:]):
        if previous.name == current.name:
            raise RetentionError(f"duplicate artifact name: {current.name}")
    # The sort is stable, so equal timestamps stay in name order.
    return sorted(
        by_name, key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True
    )


def _bucket(created_at: datetime, tier: str) -> tuple[int, ...]:
    """Return the UTC calendar bucket of ``created_at`` for ``tier``."""
    moment = created_at.astimezone(timezone.utc)
    if tier == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if tier == "daily":
        return (moment.year, moment.month, moment.day)
    if tier == "weekly":
        year, week, _ = moment.isocalendar()
        return (year, week)
    return (moment.year, moment.month)


def _protection_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact name to its reasons, in ``REASONS`` order."""
    found: dict[str, list[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            found.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.min_latest]:
        found.setdefault(artifact.name, []).append("latest")
    for tier in TIERS:
        limit = getattr(policy, tier)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = _bucket(artifact.created_at, tier)
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, []).append(tier)
    return {name: tuple(reasons) for name, reasons in found.items()}
