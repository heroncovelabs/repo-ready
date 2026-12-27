"""Plan grandfather-father-son (GFS) retention of timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set.  It only
plans; nothing is read from or deleted on disk.  An artifact is kept when any of
these applies, reported as its reasons in the order of ``REASONS``:

- ``pinned``: it is pinned, whatever the policy says;
- ``latest``: it is one of the ``min_latest`` newest artifacts (safety floor);
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact in one
  of that tier's most recent *non-empty* buckets, up to the tier's count.

Buckets are calendar hours, days, ISO 8601 weeks (Monday to Sunday) and months
in UTC.  Timestamps must be timezone-aware; other offsets are converted to UTC.
No clock is consulted, so buckets are counted back from the artifacts
themselves.  Pinned and ``latest`` artifacts still represent their buckets, so
they use up tier slots rather than adding extra ones.  Artifacts with equal
timestamps are ranked by ``artifact_id``, the greater one counting as newer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar()[:2]),
    "monthly": lambda t: (t.year, t.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``artifact_id`` must be unique within an inventory."""

    artifact_id: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str):
            raise TypeError("artifact_id must be a str")
        if not self.artifact_id:
            raise ValueError("artifact_id must not be empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        _check_count("size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise TypeError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each tier keeps, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            _check_count(name, getattr(self, name))


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of planning; every tuple is ordered newest first.

    ``reasons`` pairs each kept ``artifact_id`` with why it is kept, in the same
    order as ``keep``.  ``reclaimed_bytes`` is the total size of ``prune``.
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

    Raises ``TypeError`` for arguments of the wrong type and ``ValueError`` for
    a repeated ``artifact_id``.
    """
    ordered = _newest_first(artifacts)
    protected = _protected(ordered, policy)
    keep = tuple(a for a in ordered if a.artifact_id in protected)
    prune = tuple(a for a in ordered if a.artifact_id not in protected)
    plan = RetentionPlan(
        policy=policy,
        keep=keep,
        prune=prune,
        reasons=tuple((a.artifact_id, protected[a.artifact_id]) for a in keep),
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, ordered)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Check ``plan`` against the original inventory before acting on it.

    Raises ``RetentionSafetyError`` if a pinned or otherwise protected artifact
    is marked for deletion, if ``keep`` and ``prune`` do not list every
    inventory artifact exactly once, or if ``reclaimed_bytes`` is wrong.
    """
    ordered = _newest_first(artifacts)
    inventory = {a.artifact_id: a for a in ordered}
    protected = _protected(ordered, plan.policy)

    unsafe = sorted(a.artifact_id for a in plan.prune if a.artifact_id in protected)
    if unsafe:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {', '.join(unsafe)}"
        )

    planned = (*plan.keep, *plan.prune)
    if len(planned) != len(inventory) or {a.artifact_id: a for a in planned} != inventory:
        raise RetentionSafetyError("plan does not match the artifact inventory")

    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _check_count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must not be negative")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Validate the inventory and return it sorted newest first."""
    items = list(artifacts)
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Artifact):
            raise TypeError("artifacts must contain only Artifact instances")
        if item.artifact_id in seen:
            raise ValueError(f"duplicate artifact_id: {item.artifact_id}")
        seen.add(item.artifact_id)
    return sorted(items, key=lambda a: (_utc(a), a.artifact_id), reverse=True)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _protected(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map the id of every artifact that must be kept to its reasons."""
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    selected: dict[str, set[str]] = {
        "pinned": {a.artifact_id for a in ordered if a.pinned},
        "latest": {a.artifact_id for a in ordered[: policy.min_latest]},
    }
    for tier, bucket_of in _BUCKETS.items():
        newest: dict[tuple[int, ...], str] = {}
        limit = getattr(policy, tier)
        for artifact in ordered:
            if len(newest) == limit:
                break
            newest.setdefault(bucket_of(_utc(artifact)), artifact.artifact_id)
        selected[tier] = set(newest.values())

    protected: dict[str, tuple[str, ...]] = {}
    for artifact in ordered:
        reasons = tuple(r for r in REASONS if artifact.artifact_id in selected[r])
        if reasons:
            protected[artifact.artifact_id] = reasons
    return protected
