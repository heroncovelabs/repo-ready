"""Plan grandfather-father-son (GFS) retention of build artifacts.

Pure standard library and deterministic: no clock, filesystem or network is
used, and nothing is deleted.  :func:`plan_retention` splits artifacts into a
keep set and a prune set.

Each of the ``hourly``, ``daily``, ``weekly`` and ``monthly`` counts of a
:class:`RetentionPolicy` keeps the newest artifact in each of that many most
recent *occupied* buckets (empty hours, days, ... use up no count).  Buckets
are computed in UTC: clock hour, calendar day, ISO 8601 week (Monday to
Sunday) and calendar month.  A count of zero disables its tier.  One artifact
may satisfy several tiers.

On top of the tiers, every pinned artifact is kept, as are the ``keep_latest``
newest artifacts.  Pinned artifacts take part in the buckets and in the
latest-N floor like any other artifact.  Artifacts with equal timestamps are
ordered by name, so the one whose name sorts first counts as the newer.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "REASONS",
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_retention_plan",
]

#: Reasons for keeping an artifact, in the order they are reported.
REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

#: Maps each GFS tier to the bucket a UTC timestamp falls in.
_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda moment: (moment.year, moment.month, moment.day, moment.hour),
    "daily": lambda moment: (moment.year, moment.month, moment.day),
    "weekly": lambda moment: tuple(moment.isocalendar())[:2],
    "monthly": lambda moment: (moment.year, moment.month),
}


class RetentionSafetyError(Exception):
    """A retention plan is inconsistent or would delete a protected artifact."""


def _require_count(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must not be negative, got {value}")


@dataclass(frozen=True)
class Artifact:
    """A build artifact.

    ``name`` identifies the artifact and ``created_at`` must be timezone-aware.
    Raises :class:`TypeError` for a field of the wrong type and
    :class:`ValueError` for an empty name, a naive timestamp or a negative size.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a str, got {type(self.name).__name__}")
        if not self.name:
            raise ValueError("name must not be empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"created_at must be a datetime, got {type(self.created_at).__name__}")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"created_at of {self.name!r} must be timezone-aware")
        _require_count(self.size_bytes, "size_bytes")
        if not isinstance(self.pinned, bool):
            raise TypeError(f"pinned must be a bool, got {type(self.pinned).__name__}")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many artifacts to retain per tier, and the latest-N safety floor.

    Raises :class:`TypeError` for a non-integer count and :class:`ValueError`
    for a negative one.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for label in (*_BUCKETS, "keep_latest"):
            _require_count(getattr(self, label), label)


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` pairs each
    kept artifact's name, in ``keep`` order, with its :data:`REASONS`.
    ``reclaimed_bytes`` is the total size of ``prune`` and ``kept_bytes`` that
    of ``keep``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    reclaimed_bytes: int
    kept_bytes: int


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Validate ``artifacts`` and order them newest first, then by name."""
    items = list(artifacts)
    names: set[str] = set()
    for item in items:
        if not isinstance(item, Artifact):
            raise TypeError(f"artifacts must be Artifact instances, got {type(item).__name__}")
        if item.name in names:
            raise ValueError(f"duplicate artifact name: {item.name!r}")
        names.add(item.name)
    items.sort(key=lambda item: item.name)
    # The sort is stable, so equal timestamps stay in name order.
    items.sort(key=lambda item: item.created_at.astimezone(timezone.utc), reverse=True)
    return items


def _protections(ordered: list[Artifact], policy: RetentionPolicy) -> dict[str, set[str]]:
    """Map the name of every protected artifact to why it is protected."""
    found: dict[str, set[str]] = {}
    for item in ordered:
        if item.pinned:
            found.setdefault(item.name, set()).add("pinned")
    for item in ordered[: policy.keep_latest]:
        found.setdefault(item.name, set()).add("latest")
    for tier, bucket_of in _BUCKETS.items():
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for item in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(item.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(item.name, set()).add(tier)
    return found


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    The plan is checked with :func:`verify_retention_plan` before it is
    returned.  Raises :class:`TypeError` for a wrong argument type and
    :class:`ValueError` for duplicate artifact names.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError(f"policy must be a RetentionPolicy, got {type(policy).__name__}")
    ordered = _newest_first(artifacts)
    protected = _protections(ordered, policy)
    keep = tuple(item for item in ordered if item.name in protected)
    prune = tuple(item for item in ordered if item.name not in protected)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons=tuple(
            (item.name, tuple(reason for reason in REASONS if reason in protected[item.name]))
            for item in keep
        ),
        reclaimed_bytes=sum(item.size_bytes for item in prune),
        kept_bytes=sum(item.size_bytes for item in keep),
    )
    verify_retention_plan(plan, ordered, policy)
    return plan


def verify_retention_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to apply to ``artifacts`` under ``policy``.

    Raises :class:`RetentionSafetyError` if a pinned, latest-N or tier-selected
    artifact is marked for pruning, if ``keep`` and ``prune`` do not list every
    artifact exactly once and unchanged, or if a byte total is wrong.
    """
    ordered = _newest_first(artifacts)
    protected = _protections(ordered, policy)
    by_name = {item.name: item for item in ordered}

    for item in plan.prune:
        if item.pinned or item.name in protected:
            raise RetentionSafetyError(f"protected artifact marked for deletion: {item.name!r}")

    planned = [*plan.keep, *plan.prune]
    if len(planned) != len(by_name) or {item.name for item in planned} != set(by_name):
        raise RetentionSafetyError("plan must list every artifact exactly once")
    for item in planned:
        if item != by_name[item.name]:
            raise RetentionSafetyError(f"plan alters artifact: {item.name!r}")

    if plan.reclaimed_bytes != sum(item.size_bytes for item in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the pruned artifacts")
    if plan.kept_bytes != sum(item.size_bytes for item in plan.keep):
        raise RetentionSafetyError("kept_bytes does not match the kept artifacts")
