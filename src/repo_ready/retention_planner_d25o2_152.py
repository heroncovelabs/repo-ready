"""Plan GFS retention of build artifacts without deleting anything.

``plan_retention`` splits artifacts into ``keep`` and ``prune`` sets.  An
artifact is protected (kept) for any of these reasons:

- ``pinned``: its ``pinned`` flag is set;
- ``latest``: it is among the ``min_latest`` newest artifacts;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact of one
  of the most recent N non-empty buckets of that tier.

Buckets are UTC calendar hours, days, ISO weeks (Monday start) and months.
They are counted from the artifacts themselves rather than from the current
time, so the same inputs always give the same plan.  Pins only add protection:
pinned artifacts still count towards the floor and fill their tier buckets.
Artifacts are ordered newest first, with ties broken by name.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


class RetentionError(ValueError):
    """Raised when an artifact or retention policy is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


def _require_count(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("name must be a non-empty string")
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise RetentionError("created_at must be a timezone-aware datetime")
        try:
            self.created_at.astimezone(timezone.utc)
        except OverflowError as exc:
            raise RetentionError("created_at is out of range in UTC") from exc
        _require_count(self.size_bytes, "size_bytes")
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            _require_count(getattr(self, label), label)


@dataclass(frozen=True)
class KeptArtifact:
    """A protected artifact and why, with reasons in ``REASONS`` order."""

    artifact: Artifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, each ordered newest first."""

    keep: tuple[KeptArtifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Return a verified ``RetentionPlan``; artifact names must be unique."""
    ordered = _ordered(artifacts)
    reasons = _protection(ordered, policy)
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(
        keep=tuple(
            KeptArtifact(a, reasons[a.name]) for a in ordered if a.name in reasons
        ),
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check ``plan`` against its inputs, raising ``RetentionSafetyError``.

    The plan must list every artifact exactly once across ``keep`` and
    ``prune``, prune nothing pinned or protected by ``policy``, and report the
    total size of the pruned artifacts.
    """
    ordered = _ordered(artifacts)
    planned = [kept.artifact for kept in plan.keep] + list(plan.prune)
    if Counter(planned) != Counter(ordered):
        raise RetentionSafetyError("plan does not cover each artifact exactly once")
    protected = _protection(ordered, policy)
    unsafe = sorted(a.name for a in plan.prune if a.pinned or a.name in protected)
    if unsafe:
        raise RetentionSafetyError(
            f"plan prunes protected artifacts: {', '.join(unsafe)}"
        )
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _ordered(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return ``artifacts`` newest first, rejecting duplicate names."""
    by_name = sorted(artifacts, key=lambda a: a.name)
    for previous, current in zip(by_name, by_name[1:]):
        if previous.name == current.name:
            raise RetentionError(f"duplicate artifact name: {current.name}")
    # The sort is stable, so equal timestamps stay in name order.
    return sorted(by_name, key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True)


def _protection(
    ordered: Sequence[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact name to its reasons."""
    selected: dict[str, set[str]] = {
        "pinned": {a.name for a in ordered if a.pinned},
        "latest": {a.name for a in ordered[: policy.min_latest]},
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

    result: dict[str, tuple[str, ...]] = {}
    for artifact in ordered:
        found = tuple(r for r in REASONS if artifact.name in selected[r])
        if found:
            result[artifact.name] = found
    return result
