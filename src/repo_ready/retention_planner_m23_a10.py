"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set.  It only
plans: nothing is read from or deleted on disk, and the current time is never
consulted.

An artifact is kept when any of these rules protects it:

- ``pinned``: its ``pinned`` flag is set;
- ``latest``: it is one of the ``min_latest`` newest artifacts;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact in one
  of the N most recent buckets of that tier that contain any artifact.

Buckets are UTC calendar hours, days, ISO weeks (Monday start) and months.
Timestamps must be timezone-aware and are converted to UTC before bucketing.
The rules are independent: one artifact may satisfy several of them, and a
pinned artifact still occupies the buckets it falls in.  Artifacts are ordered
newest first, with equal instants ordered by name.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_TIERS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", lambda t: (t.year, t.month, t.day, t.hour)),
    ("daily", lambda t: (t.year, t.month, t.day)),
    ("weekly", lambda t: tuple(t.isocalendar())[:2]),
    ("monthly", lambda t: (t.year, t.month)),
)


class RetentionError(ValueError):
    """Raised when an artifact or retention policy is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact; ``name`` must be unique within a plan."""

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
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            _require_count(getattr(self, field), field)


@dataclass(frozen=True)
class KeptArtifact:
    """A retained artifact and the rules (in ``REASONS`` order) protecting it."""

    artifact: Artifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, both newest first, and the bytes pruning frees."""

    keep: tuple[KeptArtifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan."""
    ordered = _newest_first(artifacts)
    reasons = _protection_reasons(ordered, policy)
    keep = tuple(
        KeptArtifact(a, reasons[a.name]) for a in ordered if a.name in reasons
    )
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(keep, prune, sum(a.size_bytes for a in prune))
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check ``plan`` against the source ``artifacts`` and ``policy``.

    Raises ``RetentionSafetyError`` if a pinned or otherwise protected artifact
    is marked for deletion, if keep and prune do not list every source artifact
    exactly once, or if ``reclaimed_bytes`` is not the total pruned size.
    """
    ordered = _newest_first(artifacts)
    source = {a.name: a for a in ordered}
    protected = _protection_reasons(ordered, policy)
    for artifact in plan.prune:
        if artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name!r}"
            )
    planned = [k.artifact for k in plan.keep] + list(plan.prune)
    if len(planned) != len(source) or {a.name: a for a in planned} != source:
        raise RetentionSafetyError("plan does not match the source artifacts")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    by_name = sorted(artifacts, key=lambda a: a.name)
    for first, second in zip(by_name, by_name[1:]):
        if first.name == second.name:
            raise RetentionError(f"duplicate artifact name: {first.name!r}")
    # The sort is stable, so equal instants stay in name order.
    return sorted(by_name, key=_utc, reverse=True)


def _protection_reasons(
    ordered: Sequence[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected name to its reasons; ``ordered`` is newest first."""
    matched: dict[str, set[str]] = {
        "pinned": {a.name for a in ordered if a.pinned},
        "latest": {a.name for a in ordered[: policy.min_latest]},
    }
    for tier, bucket_of in _TIERS:
        newest: dict[tuple[int, ...], str] = {}
        for artifact in ordered:
            newest.setdefault(bucket_of(_utc(artifact)), artifact.name)
        matched[tier] = set(list(newest.values())[: getattr(policy, tier)])

    result: dict[str, tuple[str, ...]] = {}
    for artifact in ordered:
        found = tuple(r for r in REASONS if artifact.name in matched[r])
        if found:
            result[artifact.name] = found
    return result
