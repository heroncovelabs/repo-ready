"""Plan GFS (hourly/daily/weekly/monthly) retention of build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set.  It only
plans: nothing is read from or deleted on disk.

For each granularity with a count of ``N``, the newest artifact of each of the
``N`` most recent *non-empty* buckets is kept.  Buckets are calendar hours,
days, ISO weeks (starting Monday) and months in UTC, so no clock is needed and
gaps between builds do not use up the counts.  One artifact may satisfy several
rules.  Independently of those counts, pinned artifacts and the ``min_latest``
newest artifacts are always kept.

Results are ordered newest first, with equal timestamps ordered by name, so the
same inputs in any order produce an identical ``RetentionPlan``.  Invalid input
raises ``RetentionError``; a plan that would delete a protected artifact raises
``RetentionSafetyError``.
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
    """Raised when an artifact or retention policy is invalid."""


class RetentionSafetyError(RuntimeError):
    """Raised when a plan is unsafe or inconsistent with its inputs."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``name`` must be unique within a planning run.

    ``created_at`` must be timezone-aware.  Any offset is accepted and is
    converted to UTC for ordering and bucketing.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("name must be a non-empty string")
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise RetentionError("created_at must be a timezone-aware datetime")
        _require_count(self.size_bytes, "size_bytes")
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to retain per granularity, plus the safety floor."""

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
    """The outcome of a planning run.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` parallels
    ``keep``: each item is ``(name, reasons)`` with reasons in ``REASONS``
    order.  ``reclaimed_bytes`` is the total size of ``prune``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan."""
    ordered = _newest_first(artifacts)
    reasons = _keep_reasons(ordered, policy)
    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons=tuple((a.name, reasons[a.name]) for a in keep),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to apply to ``artifacts`` under ``policy``.

    Raises ``RetentionSafetyError`` if a pinned or otherwise protected artifact
    is marked for deletion, if ``keep`` and ``prune`` do not list every artifact
    exactly once and unchanged, or if ``reclaimed_bytes`` is wrong.
    """
    ordered = _newest_first(artifacts)
    protected = _keep_reasons(ordered, policy)
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in protected)
    if unsafe:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {', '.join(unsafe)}"
        )
    planned = (*plan.keep, *plan.prune)
    by_name = {a.name: a for a in ordered}
    if len(planned) != len(ordered) or {a.name: a for a in planned} != by_name:
        raise RetentionSafetyError("plan does not match the artifacts")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return ``artifacts`` newest first, rejecting duplicate names."""
    by_name: dict[str, Artifact] = {}
    for artifact in artifacts:
        if artifact.name in by_name:
            raise RetentionError(f"duplicate artifact name: {artifact.name}")
        by_name[artifact.name] = artifact
    # The sort is stable, so equal timestamps stay in name order.
    return sorted((by_name[n] for n in sorted(by_name)), key=_utc, reverse=True)


def _keep_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each name to keep to its reasons; ``ordered`` is newest first."""
    found: dict[str, set[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            found.setdefault(artifact.name, set()).add("pinned")
    for artifact in ordered[: policy.min_latest]:
        found.setdefault(artifact.name, set()).add("latest")
    for reason, bucket_of in _BUCKETS:
        limit = getattr(policy, reason)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, set()).add(reason)
    return {
        name: tuple(r for r in REASONS if r in reasons)
        for name, reasons in found.items()
    }
