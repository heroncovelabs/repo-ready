"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set; it never
touches the filesystem or reads the clock.

Each tier (hourly, daily, weekly, monthly) keeps the newest artifact in each of
its ``count`` most recent *non-empty* buckets.  Buckets are computed in UTC:
clock hour, calendar day, ISO week (Monday to Sunday) and calendar month.  Tiers
are evaluated independently, so one artifact may satisfy several of them.

Independently of the tier counts, pinned artifacts and the ``min_latest`` newest
artifacts are always kept.  Every plan is checked by ``verify_plan`` before it is
returned.  Artifacts are ordered newest first, with ties broken by ascending
``artifact_id``, so the input order never changes the result.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

TIERS = ("hourly", "daily", "weekly", "monthly")
REASONS = ("pinned", "latest", *TIERS)

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


class RetentionError(ValueError):
    """Raised when an artifact, policy or pin list is invalid."""


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete protected data or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``created_at`` must be timezone-aware."""

    artifact_id: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per tier and the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of planning.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` holds one
    ``(artifact_id, reasons)`` pair per kept artifact, in ``keep`` order, with
    reasons ordered as in ``REASONS``.  ``reclaimed_bytes`` is the total size of
    ``prune``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    *,
    pinned_ids: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    An artifact is pinned if its ``pinned`` flag is set or its id is listed in
    ``pinned_ids``; ids that match no artifact are ignored.  Raises
    ``RetentionError`` for invalid input, including duplicate artifact ids.
    """
    _validate_policy(policy)
    ordered = _ordered(artifacts)
    pins = _pins(pinned_ids)

    found: dict[str, set[str]] = {a.artifact_id: set() for a in ordered}
    for artifact in ordered:
        if artifact.pinned or artifact.artifact_id in pins:
            found[artifact.artifact_id].add("pinned")
    for artifact in ordered[: policy.min_latest]:
        found[artifact.artifact_id].add("latest")
    for tier in TIERS:
        count = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            bucket = _BUCKETS[tier](artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                found[artifact.artifact_id].add(tier)

    keep = tuple(a for a in ordered if found[a.artifact_id])
    prune = tuple(a for a in ordered if not found[a.artifact_id])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons=tuple(
            (a.artifact_id, tuple(r for r in REASONS if r in found[a.artifact_id]))
            for a in keep
        ),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, ordered, policy, pinned_ids=pins)
    return plan


def verify_plan(
    plan: RetentionPlan,
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    *,
    pinned_ids: Iterable[str] = (),
) -> None:
    """Check that ``plan`` is safe to execute against ``artifacts``.

    Raises ``RetentionSafetyError`` if a pinned or latest-N artifact, or one the
    plan records a keep reason for, is marked for deletion; if ``keep`` and
    ``prune`` do not split ``artifacts`` exactly; or if ``reclaimed_bytes`` is
    wrong.  Raises ``RetentionError`` for invalid input.
    """
    _validate_policy(policy)
    ordered = _ordered(artifacts)
    pins = _pins(pinned_ids)

    protected = {a.artifact_id for a in ordered if a.pinned or a.artifact_id in pins}
    protected.update(a.artifact_id for a in ordered[: policy.min_latest])
    protected.update(artifact_id for artifact_id, _ in plan.reasons)
    unsafe = sorted(
        {a.artifact_id for a in plan.prune if a.pinned or a.artifact_id in protected}
    )
    if unsafe:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {', '.join(unsafe)}"
        )
    planned = (*plan.keep, *plan.prune)
    if len(planned) != len(ordered) or set(planned) != set(ordered):
        raise RetentionSafetyError("keep and prune do not split the artifacts exactly")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _validate_policy(policy: RetentionPolicy) -> None:
    for name in (*TIERS, "min_latest"):
        if not _is_count(getattr(policy, name)):
            raise RetentionError(f"{name} must be a non-negative integer")


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _pins(pinned_ids: Iterable[str]) -> frozenset[str]:
    # A bare string would silently be read as one pin per character.
    if isinstance(pinned_ids, str):
        raise RetentionError("pinned_ids must be a collection of ids, not a string")
    return frozenset(pinned_ids)


def _ordered(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Validate ``artifacts`` and return them newest first, ties by id."""
    items = list(artifacts)
    ids: set[str] = set()
    for item in items:
        _validate_artifact(item)
        if item.artifact_id in ids:
            raise RetentionError(f"duplicate artifact_id: {item.artifact_id}")
        ids.add(item.artifact_id)
    items.sort(key=lambda a: a.artifact_id)
    # The sort is stable, also when reversed, so ties stay in id order.
    items.sort(key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True)
    return items


def _validate_artifact(artifact: Artifact) -> None:
    if not isinstance(artifact.artifact_id, str) or not artifact.artifact_id:
        raise RetentionError("artifact_id must be a non-empty string")
    label = artifact.artifact_id
    created = artifact.created_at
    if not isinstance(created, datetime) or created.utcoffset() is None:
        raise RetentionError(f"{label}: created_at must be a timezone-aware datetime")
    if not _is_count(artifact.size_bytes):
        raise RetentionError(f"{label}: size_bytes must be a non-negative integer")
    if not isinstance(artifact.pinned, bool):
        raise RetentionError(f"{label}: pinned must be a bool")
