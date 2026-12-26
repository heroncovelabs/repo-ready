"""Plan GFS (hourly/daily/weekly/monthly) retention of build artifacts.

``plan_retention`` splits timestamped artifacts into ``keep`` and ``prune`` sets
without touching any file.  An artifact is kept when at least one rule protects
it:

- ``pinned``: the artifact is safety-pinned;
- ``latest``: it is one of the ``min_latest`` newest artifacts;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact of one
  of that tier's N most recent *non-empty* buckets.

Buckets are UTC calendar hours, days, ISO weeks (starting Monday) and months, so
no clock is read.  Pinned artifacts take part in the latest-N floor and in the
buckets like any other artifact.  Artifacts are ordered newest first, ties
broken by name, so the same inputs always produce the same plan.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType

_BUCKETS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda t: (t.year, t.month, t.day, t.hour)),
    ("daily", lambda t: (t.year, t.month, t.day)),
    ("weekly", lambda t: tuple(t.isocalendar())[:2]),
    ("monthly", lambda t: (t.year, t.month)),
)


class RetentionError(ValueError):
    """Raised when an artifact, a policy or the artifact collection is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


def _require_count(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``name`` identifies it within a plan."""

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
    """Bucket counts per GFS tier and the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            _require_count(getattr(self, label), label)


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of a retention run.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each kept
    name to the rules protecting it, in the order ``pinned``, ``latest``,
    ``hourly``, ``daily``, ``weekly``, ``monthly``.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan."""
    ordered = _ordered(artifacts)
    reasons = _protection_reasons(ordered, policy)
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons=MappingProxyType(reasons),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise ``RetentionSafetyError`` if ``plan`` is unsafe for these inputs.

    Every artifact must appear exactly once, unchanged, in ``keep`` or
    ``prune``, and no pinned or otherwise protected artifact may be pruned.
    """
    ordered = _ordered(artifacts)
    by_name = {a.name: a for a in ordered}
    planned = (*plan.keep, *plan.prune)
    if len(planned) != len(by_name) or {a.name: a for a in planned} != by_name:
        raise RetentionSafetyError("plan does not match the artifacts")
    protected = _protection_reasons(ordered, policy)
    for artifact in plan.prune:
        if artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name!r}"
            )


def _ordered(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return the artifacts newest first (ties by name), rejecting duplicates."""
    by_name: dict[str, Artifact] = {}
    for artifact in artifacts:
        if artifact.name in by_name:
            raise RetentionError(f"duplicate artifact name: {artifact.name!r}")
        by_name[artifact.name] = artifact
    named = sorted(by_name.values(), key=lambda a: a.name)
    # The sort is stable even when reversed, so equal instants stay name-ordered.
    return sorted(named, key=_utc, reverse=True)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _protection_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected name to its rules; ``ordered`` must be newest first."""
    found: dict[str, list[str]] = {}
    for index, artifact in enumerate(ordered):
        if artifact.pinned:
            found.setdefault(artifact.name, []).append("pinned")
        if index < policy.min_latest:
            found.setdefault(artifact.name, []).append("latest")
    for tier, bucket_of in _BUCKETS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, []).append(tier)
    return {name: tuple(rules) for name, rules in found.items()}
