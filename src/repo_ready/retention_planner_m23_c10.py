"""Plan which build artifacts to keep or prune under a GFS retention policy.

``plan_retention`` splits timestamped artifacts into ``keep`` and ``prune``
sets.  An artifact is kept when any of these rules protects it:

- ``pinned``: the artifact carries a safety pin;
- ``latest``: it is one of the ``keep_latest`` newest artifacts;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact of one
  of the newest N buckets of that tier, where N is the tier's count.

Buckets are UTC calendar hours, days, ISO 8601 weeks (Monday start) and months.
Only buckets that contain an artifact count towards N, so no clock is needed and
gaps between builds do not use up retention.  Pinned and ``latest`` artifacts
take part in bucketing like any other.  Artifacts with equal timestamps are
ranked by name, ascending.

Nothing is deleted here: the result is only a plan, checked by ``verify_plan``
before it is returned.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")


class RetentionError(ValueError):
    """Raised when an artifact or a retention policy is invalid."""


class RetentionSafetyError(RetentionError):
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
        if not isinstance(self.created_at, datetime) or (
            self.created_at.utcoffset() is None
        ):
            raise RetentionError("created_at must be a timezone-aware datetime")
        _require_count(self.size_bytes, "size_bytes")
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per tier and the latest-N safety floor."""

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
    kept name, in ``keep`` order, with the rules protecting it, ordered as in
    ``REASONS``.  ``reclaimed_bytes`` is the total size of ``prune``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = _newest_first(artifacts)
    protected = _protection_reasons(ordered, policy)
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
    """Raise ``RetentionSafetyError`` unless ``plan`` is safe to carry out.

    The plan must list every input artifact exactly once and unaltered, prune
    nothing that is pinned or protected by ``policy``, and report the correct
    ``reclaimed_bytes``.
    """
    ordered = _newest_first(artifacts)
    by_name = {a.name: a for a in ordered}
    planned = (*plan.keep, *plan.prune)
    if len(planned) != len(by_name) or {a.name: a for a in planned} != by_name:
        raise RetentionSafetyError("plan does not match the input artifacts")

    protected = _protection_reasons(ordered, policy)
    unsafe = sorted(a.name for a in plan.prune if a.name in protected)
    if unsafe:
        raise RetentionSafetyError(
            f"plan prunes protected artifacts: {', '.join(unsafe)}"
        )
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Order artifacts newest first, rejecting duplicate names."""
    by_name = sorted(artifacts, key=lambda a: a.name)
    for previous, current in zip(by_name, by_name[1:]):
        if previous.name == current.name:
            raise RetentionError(f"duplicate artifact name: {current.name}")
    # Compare in UTC: datetimes sharing a tzinfo compare by wall clock and
    # ignore ``fold``.  The sort is stable, so equal instants stay in name order.
    return sorted(
        by_name, key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True
    )


def _protection_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected name to its reasons; ``ordered`` is newest first."""
    found: dict[str, set[str]] = {}
    for index, artifact in enumerate(ordered):
        if artifact.pinned:
            found.setdefault(artifact.name, set()).add("pinned")
        if index < policy.keep_latest:
            found.setdefault(artifact.name, set()).add("latest")

    for tier in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, tier)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = _bucket(artifact.created_at, tier)
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, set()).add(tier)

    return {
        name: tuple(reason for reason in REASONS if reason in reasons)
        for name, reasons in found.items()
    }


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
