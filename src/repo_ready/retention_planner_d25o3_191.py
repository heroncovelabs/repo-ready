"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets without touching
any storage.  An artifact is kept when at least one of these rules applies:

- ``pinned``: it carries the safety pin;
- ``latest``: it is one of the ``min_latest`` newest artifacts;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact in one
  of the newest N non-empty buckets of that tier.

Buckets are calendar hours, calendar days, ISO 8601 weeks (starting Monday) and
calendar months, all evaluated in UTC.  Counts refer to buckets that hold at
least one artifact, so no current time is needed and gaps do not use up a
count.  Pinned and latest artifacts still occupy their buckets.  Artifacts with
equal timestamps are ordered by name, so the same inputs always produce the
same ``RetentionPlan``.

Invalid input raises ``RetentionPlanError``.  A plan that would delete a pinned
or protected artifact raises ``RetentionSafetyError``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


class RetentionPlanError(ValueError):
    """Raised when an artifact or a retention policy is invalid."""


class RetentionSafetyError(RetentionPlanError):
    """Raised when a plan would delete an artifact that must be preserved."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionPlanError("name must be a non-empty string")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.utcoffset() is None
        ):
            raise RetentionPlanError("created_at must be a timezone-aware datetime")
        _require_count(self.size_bytes, "size_bytes")
        if not isinstance(self.pinned, bool):
            raise RetentionPlanError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each tier to keep, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            _require_count(getattr(self, field), field)


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of applying ``policy`` to a set of artifacts.

    ``keep`` and ``prune`` are ordered newest first, then by name.  ``reasons``
    pairs each kept name, in ``keep`` order, with its rules in ``REASONS`` order.
    """

    policy: RetentionPolicy
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan.

    Names identify artifacts for deletion and therefore must be unique.
    """
    ordered = _newest_first(artifacts)
    if len({a.name for a in ordered}) != len(ordered):
        raise RetentionPlanError("artifact names must be unique")

    found: dict[str, set[str]] = {a.name: set() for a in ordered}
    for artifact in ordered:
        if artifact.pinned:
            found[artifact.name].add("pinned")
    for artifact in ordered[: policy.min_latest]:
        found[artifact.name].add("latest")
    for tier, bucket_of in _BUCKETS.items():
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in seen:
                seen.add(bucket)
                found[artifact.name].add(tier)

    keep = tuple(a for a in ordered if found[a.name])
    prune = tuple(a for a in ordered if not found[a.name])
    plan = RetentionPlan(
        policy=policy,
        keep=keep,
        prune=prune,
        reasons=tuple(
            (a.name, tuple(r for r in REASONS if r in found[a.name])) for a in keep
        ),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` is unsafe to execute.

    Checks that no pinned, latest-N or otherwise protected artifact is marked
    for deletion and that ``reclaimed_bytes`` matches the prune set.
    """
    pruned = {a.name for a in plan.prune}
    if any(a.pinned for a in plan.prune):
        raise RetentionSafetyError("a pinned artifact is marked for deletion")
    latest = _newest_first((*plan.keep, *plan.prune))[: plan.policy.min_latest]
    if any(a.name in pruned for a in latest):
        raise RetentionSafetyError("a latest-N artifact is marked for deletion")
    protected = {a.name for a in plan.keep} | {name for name, _ in plan.reasons}
    if pruned & protected:
        raise RetentionSafetyError("a protected artifact is marked for deletion")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionPlanError(f"{label} must be a non-negative integer")


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    by_name = sorted(artifacts, key=lambda a: a.name)
    # The sort is stable, so equal timestamps stay in name order.
    return sorted(by_name, key=_utc, reverse=True)
