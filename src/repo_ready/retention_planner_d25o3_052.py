"""Plan GFS (hourly/daily/weekly/monthly) retention of build artifacts.

Pure standard library.  :func:`plan_retention` splits :class:`Artifact`
records into a keep set and a prune set according to a
:class:`RetentionPolicy`.  Nothing is deleted and no clock is read.

Buckets are calendar periods in UTC: the clock hour, the day, the ISO 8601
week (Monday to Sunday) and the calendar month.  A tier with count ``N`` keeps
the newest artifact in each of the ``N`` most recent buckets that hold at
least one artifact, so empty periods do not use up the count.  Tiers are
independent: one artifact may be kept by several of them.

Pinned artifacts are always kept, and so are the newest ``keep_latest``
artifacts, whatever the tier counts are.  Both kinds still take part in the
tier buckets like any other artifact.

Artifacts are ordered newest first; equal timestamps are ordered by name, and
the first in that order counts as the newest.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "REASONS",
    "Artifact",
    "RetentionDecision",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]

#: Reasons an artifact is kept, in the order a decision lists them.
REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda moment: (moment.year, moment.month, moment.day, moment.hour)),
    ("daily", lambda moment: (moment.year, moment.month, moment.day)),
    ("weekly", lambda moment: tuple(moment.isocalendar())[:2]),
    ("monthly", lambda moment: (moment.year, moment.month)),
)


class RetentionSafetyError(RuntimeError):
    """A retention plan would lose a protected artifact or is inconsistent."""


def _require_count(label: str, value: object) -> None:
    """Require ``value`` to be a non-negative integer (``bool`` excluded)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must not be negative: {value}")


@dataclass(frozen=True)
class Artifact:
    """One build artifact.

    ``name`` identifies the artifact and ``created_at`` must be timezone-aware;
    it is stored converted to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a str, not {type(self.name).__name__}")
        if not self.name:
            raise ValueError("name must not be empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError(
                f"created_at must be a datetime, not {type(self.created_at).__name__}"
            )
        if self.created_at.utcoffset() is None:
            raise ValueError(f"created_at must be timezone-aware: {self.name!r}")
        _require_count("size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise TypeError(f"pinned must be a bool, not {type(self.pinned).__name__}")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each tier to keep, and the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _require_count(label, getattr(self, label))


@dataclass(frozen=True)
class RetentionDecision:
    """An artifact and why it is kept; no reasons means it is pruned."""

    artifact: Artifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`, each set ordered newest first."""

    keep: tuple[RetentionDecision, ...]
    prune: tuple[RetentionDecision, ...]
    reclaimed_bytes: int
    kept_bytes: int


def _ordered(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Validate the artifacts and return them newest first."""
    items = list(artifacts)
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Artifact):
            raise TypeError(f"expected an Artifact, not {type(item).__name__}")
        if item.name in seen:
            raise ValueError(f"duplicate artifact name: {item.name!r}")
        seen.add(item.name)
    items.sort(key=lambda item: item.name)
    # The sort is stable, so equal timestamps stay in name order.
    items.sort(key=lambda item: item.created_at, reverse=True)
    return items


def _protection(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each artifact name to the reasons it must be kept."""
    reasons: dict[str, list[str]] = {item.name: [] for item in ordered}
    for item in ordered:
        if item.pinned:
            reasons[item.name].append("pinned")
    for item in ordered[: policy.keep_latest]:
        reasons[item.name].append("latest")
    for tier, bucket_of in _BUCKETS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for item in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(item.created_at)
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[item.name].append(tier)
    return {name: tuple(found) for name, found in reasons.items()}


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check ``plan`` against the artifacts and policy it was made for.

    Protection is worked out again from ``artifacts`` and ``policy``; the
    reasons recorded in ``plan`` are not trusted.

    Raises:
        RetentionSafetyError: a pinned or otherwise protected artifact is
            marked for pruning, the two sets do not hold every artifact exactly
            once and unchanged, or a byte total is wrong.
    """
    ordered = _ordered(artifacts)
    protected = _protection(ordered, policy)
    for decision in plan.prune:
        name = decision.artifact.name
        if decision.artifact.pinned or protected.get(name):
            raise RetentionSafetyError(f"protected artifact marked for deletion: {name!r}")

    expected = {item.name: item for item in ordered}
    planned = [decision.artifact for decision in (*plan.keep, *plan.prune)]
    if len(planned) != len(expected) or {item.name: item for item in planned} != expected:
        raise RetentionSafetyError("plan does not cover every artifact exactly once")

    if plan.reclaimed_bytes != sum(d.artifact.size_bytes for d in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")
    if plan.kept_bytes != sum(d.artifact.size_bytes for d in plan.keep):
        raise RetentionSafetyError("kept_bytes does not match the keep set")


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    The plan is checked with :func:`verify_plan` before it is returned.

    Raises:
        TypeError: an item is not an :class:`Artifact`, or ``policy`` is not a
            :class:`RetentionPolicy`.
        ValueError: two artifacts share a name.
        RetentionSafetyError: the plan failed verification.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError(f"policy must be a RetentionPolicy, not {type(policy).__name__}")
    ordered = _ordered(artifacts)
    protected = _protection(ordered, policy)
    decisions = [RetentionDecision(item, protected[item.name]) for item in ordered]
    keep = tuple(decision for decision in decisions if decision.reasons)
    prune = tuple(decision for decision in decisions if not decision.reasons)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(decision.artifact.size_bytes for decision in prune),
        kept_bytes=sum(decision.artifact.size_bytes for decision in keep),
    )
    verify_plan(plan, ordered, policy)
    return plan
