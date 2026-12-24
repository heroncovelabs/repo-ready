"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into a keep set and a prune set.  It
only plans: nothing is read from or deleted on disk, and the clock is never
consulted.  An artifact is kept when at least one of these rules protects it:

``pinned``
    Its ``pinned`` flag is set.
``latest``
    It is among the ``keep_latest`` newest artifacts (the safety floor, which
    applies even when every tier count is zero).
``hourly``, ``daily``, ``weekly``, ``monthly``
    It is the newest artifact of one of the N most recent buckets of that tier,
    N being the policy's count for the tier.

Buckets are calendar hours, days, ISO 8601 weeks (starting Monday) and months
in UTC.  Only buckets holding at least one artifact count towards N, so a gap
in the build history does not use up retention.  Tiers are evaluated
independently over all artifacts, pinned ones included, so one artifact may be
kept for several reasons.

Timestamps must be timezone-aware; non-UTC offsets are converted to UTC before
bucketing.  Artifacts are ordered newest first, ties broken by ascending name,
so the same inputs in any order produce the same :class:`RetentionPlan`.
Invalid input raises :class:`RetentionPlanError`; a plan that would delete a
protected artifact raises :class:`RetentionSafetyError`.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "REASONS",
    "Artifact",
    "RetentionPlan",
    "RetentionPlanError",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_retention_plan",
]

#: Protection reasons, in the order they are listed for a kept artifact.
REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


class RetentionPlanError(ValueError):
    """Raised when an artifact or a retention policy is invalid."""


class RetentionSafetyError(RuntimeError):
    """Raised when a plan is unsafe or its accounting is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``name`` must be unique within a planning run."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionPlanError("artifact name must be a non-empty string")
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
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _require_count(getattr(self, field), field)


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of one planning run.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` pairs each
    kept artifact's name with its protection reasons, in ``keep`` order.
    ``reclaimed_bytes`` is the total size of the pruned artifacts.
    """

    policy: RetentionPolicy
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    if not isinstance(policy, RetentionPolicy):
        raise RetentionPlanError("policy must be a RetentionPolicy")
    ordered = _newest_first(artifacts)
    protected = _protected(ordered, policy)
    keep = tuple(a for a in ordered if a.name in protected)
    prune = tuple(a for a in ordered if a.name not in protected)
    plan = RetentionPlan(
        policy=policy,
        keep=keep,
        prune=prune,
        reasons=tuple((a.name, protected[a.name]) for a in keep),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_retention_plan(plan)
    return plan


def verify_retention_plan(plan: RetentionPlan) -> None:
    """Check that ``plan`` never deletes a pinned or protected artifact.

    Protection is recomputed from the plan's policy and artifacts rather than
    trusted from ``plan.reasons``.  Raises :class:`RetentionSafetyError` when an
    artifact appears twice, a protected artifact is marked for pruning, or
    ``reclaimed_bytes`` differs from the total size of the pruned artifacts.
    """
    try:
        ordered = _newest_first((*plan.keep, *plan.prune))
    except RetentionPlanError as exc:
        raise RetentionSafetyError(f"plan holds invalid artifacts: {exc}") from exc
    protected = _protected(ordered, plan.policy)
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name!r}"
            )
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionPlanError(f"{label} must be a non-negative integer")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Validate ``artifacts`` and order them by newest time, then name."""
    items = list(artifacts)
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Artifact):
            raise RetentionPlanError("artifacts must be Artifact instances")
        if item.name in seen:
            raise RetentionPlanError(f"duplicate artifact name: {item.name!r}")
        seen.add(item.name)
    items.sort(key=lambda a: a.name)
    # Stable sort: equal timestamps stay in ascending name order.
    items.sort(key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True)
    return items


def _protected(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact name to its reasons, in ``REASONS`` order."""
    selected: dict[str, set[str]] = {
        "pinned": {a.name for a in ordered if a.pinned},
        "latest": {a.name for a in ordered[: policy.keep_latest]},
    }
    for tier, bucket_of in _BUCKETS.items():
        limit = getattr(policy, tier)
        newest: dict[Hashable, str] = {}
        for artifact in ordered:
            if len(newest) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            newest.setdefault(bucket, artifact.name)
        selected[tier] = set(newest.values())

    protected: dict[str, tuple[str, ...]] = {}
    for artifact in ordered:
        reasons = tuple(r for r in REASONS if artifact.name in selected[r])
        if reasons:
            protected[artifact.name] = reasons
    return protected
