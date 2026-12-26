"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set. It only
plans: nothing is read from or deleted on disk, and no clock is consulted.

An artifact is kept when at least one of these reasons applies:

- ``pinned``: its ``pinned`` flag is set;
- ``latest``: it is one of the ``keep_latest`` newest artifacts;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact in one
  of the most recent N buckets of that tier, N being the policy count.

Buckets are calendar hours, days, ISO weeks (starting Monday) and months in
UTC.  Only buckets that contain an artifact use up a tier's count, so gaps in
the build history do not shorten retention.  Tiers are evaluated independently
over all artifacts (pinned ones included), and one artifact may satisfy several.
Artifacts with equal timestamps are ranked by name, the smaller name counting
as newer.

Results are ordered newest first.  Invalid input raises ``RetentionError``; a
plan that would delete a protected artifact raises ``RetentionSafetyError``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


class RetentionError(ValueError):
    """Raised when an artifact or retention policy is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan is unsafe or inconsistent with its inputs."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact.

    ``name`` identifies the artifact and must be unique within a plan.
    ``created_at`` must be timezone-aware; it is compared and bucketed in UTC.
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
        _require_count("size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each tier keeps, plus the latest-N safety floor.

    ``keep_latest`` applies regardless of the tier counts.  It defaults to 1 so
    that an all-zero policy still preserves the newest artifact.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*_BUCKETS, "keep_latest"):
            _require_count(field, getattr(self, field))


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of ``plan_retention``.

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
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = _newest_first(artifacts)
    protections = _protections(ordered, policy)
    keep = tuple(a for a in ordered if a.name in protections)
    prune = tuple(a for a in ordered if a.name not in protections)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons=tuple((a.name, protections[a.name]) for a in keep),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to apply to ``artifacts`` under ``policy``.

    Call this before deleting if the plan was stored, edited, or built against
    an inventory that may since have changed.  Raises ``RetentionSafetyError``
    unless ``keep`` and ``prune`` together hold each artifact exactly once, no
    pinned or otherwise protected artifact is in ``prune``, and
    ``reclaimed_bytes`` matches the pruned sizes.
    """
    ordered = _newest_first(artifacts)
    by_name = {a.name: a for a in ordered}
    planned = (*plan.keep, *plan.prune)
    if len(planned) != len(by_name) or {a.name: a for a in planned} != by_name:
        raise RetentionSafetyError("plan does not match the artifacts")
    protections = _protections(ordered, policy)
    for artifact in plan.prune:
        if artifact.name in protections:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name!r}"
            )
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(field: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionError(f"{field} must be a non-negative integer")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return ``artifacts`` newest first, rejecting duplicate names."""
    by_name: dict[str, Artifact] = {}
    for artifact in artifacts:
        if artifact.name in by_name:
            raise RetentionError(f"duplicate artifact name: {artifact.name!r}")
        by_name[artifact.name] = artifact
    ordered = sorted(by_name.values(), key=lambda a: a.name)
    # The sort is stable, so equal timestamps stay in name order.
    ordered.sort(key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True)
    return ordered


def _protections(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected name to its reasons; ``ordered`` is newest first."""
    selected: dict[str, set[str]] = {
        "pinned": {a.name for a in ordered if a.pinned},
        "latest": {a.name for a in ordered[: policy.keep_latest]},
    }
    for tier, bucket_of in _BUCKETS.items():
        limit = getattr(policy, tier)
        newest: dict[tuple[int, ...], str] = {}
        for artifact in ordered:
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in newest and len(newest) < limit:
                newest[bucket] = artifact.name
        selected[tier] = set(newest.values())

    protections: dict[str, tuple[str, ...]] = {}
    for artifact in ordered:
        reasons = tuple(r for r in REASONS if artifact.name in selected[r])
        if reasons:
            protections[artifact.name] = reasons
    return protections
