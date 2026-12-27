"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into a keep set and a prune set.  An
artifact is kept when at least one of these rules selects it:

- ``pinned``: the artifact is pinned, whatever its age;
- ``latest``: it is among the ``min_latest`` newest artifacts (pinned ones
  included in the count), whatever the bucket counts are;
- ``hourly``, ``daily``, ``weekly``, ``monthly``: it is the newest artifact in
  one of the N most recent buckets of that period.

Buckets are UTC calendar hours, days, ISO weeks (starting Monday) and months.
Only buckets holding at least one artifact count towards N, so gaps between
builds never use up retention.  Rules are evaluated independently and one
artifact may satisfy several of them.  Artifacts with equal timestamps are
ordered by id, so the plan never depends on input order or on the clock.

This module only plans; it never deletes anything.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from datetime import datetime, timezone

_BUCKET_KEYS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: tuple(ts.isocalendar()[:2])),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


class RetentionSafetyError(RuntimeError):
    """A retention plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class BuildArtifact:
    """A build artifact; its timezone-aware timestamp is normalized to UTC."""

    id: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.id, str):
            raise TypeError("artifact id must be a string")
        if not self.id.strip():
            raise ValueError("artifact id must not be empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"artifact {self.id!r}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.id!r}: created_at must be timezone-aware")
        _require_count(f"artifact {self.id!r}: size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise TypeError(f"artifact {self.id!r}: pinned must be a boolean")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Buckets to retain per period, plus the ``min_latest`` safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field in fields(self):
            _require_count(field.name, getattr(self, field.name))


@dataclass(frozen=True)
class KeptArtifact:
    """An artifact to keep and the names of every rule that selected it."""

    artifact: BuildArtifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, each ordered newest first."""

    keep: tuple[KeptArtifact, ...]
    prune: tuple[BuildArtifact, ...]

    @property
    def keep_ids(self) -> tuple[str, ...]:
        return tuple(kept.artifact.id for kept in self.keep)

    @property
    def prune_ids(self) -> tuple[str, ...]:
        return tuple(artifact.id for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(kept.artifact.size_bytes for kept in self.keep)

    @property
    def reclaimed_bytes(self) -> int:
        """Bytes freed by deleting every artifact in the prune set."""
        return sum(artifact.size_bytes for artifact in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [
                {"id": kept.artifact.id, "reasons": list(kept.reasons)} for kept in self.keep
            ],
            "prune": list(self.prune_ids),
            "retained_bytes": self.retained_bytes,
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def plan_retention(artifacts: Iterable[BuildArtifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan.

    No artifacts yield an empty plan.  Raises ``TypeError`` for malformed input
    and ``ValueError`` for duplicate artifact ids.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    ordered = _newest_first(artifacts)

    reasons: dict[str, list[str]] = {artifact.id: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.id].append("pinned")
    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.id].append("latest")
    for period, bucket_key in _BUCKET_KEYS:
        limit = getattr(policy, period)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.id].append(period)

    plan = RetentionPlan(
        keep=tuple(KeptArtifact(a, tuple(reasons[a.id])) for a in ordered if reasons[a.id]),
        prune=tuple(a for a in ordered if not reasons[a.id]),
    )
    verify_retention_plan(plan, ordered, policy)
    return plan


def verify_retention_plan(
    plan: RetentionPlan, artifacts: Iterable[BuildArtifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to execute against ``artifacts``.

    Protection is derived again from ``artifacts`` rather than trusted from the
    plan.  Raises :class:`RetentionSafetyError` if a pinned or latest-N artifact
    is marked for deletion, or if keep and prune do not hold every artifact
    exactly once (so nothing can be both kept and deleted).
    """
    ordered = _newest_first(artifacts)
    prune_ids = set(plan.prune_ids)
    protected = {artifact.id for artifact in ordered if artifact.pinned}
    protected.update(artifact.id for artifact in ordered[: policy.min_latest])
    unsafe = sorted(protected & prune_ids)
    if unsafe:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {', '.join(unsafe)}"
        )

    planned = [kept.artifact for kept in plan.keep] + list(plan.prune)
    if sorted(planned, key=lambda a: a.id) != sorted(ordered, key=lambda a: a.id):
        raise RetentionSafetyError("plan must hold every artifact exactly once")


def _newest_first(artifacts: Iterable[BuildArtifact]) -> list[BuildArtifact]:
    """Validate and order artifacts by descending timestamp, then ascending id."""
    by_id: dict[str, BuildArtifact] = {}
    for artifact in artifacts:
        if not isinstance(artifact, BuildArtifact):
            raise TypeError("artifacts must be BuildArtifact instances")
        if artifact.id in by_id:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        by_id[artifact.id] = artifact
    ordered = sorted(by_id.values(), key=lambda a: a.id)
    # The sort is stable even when reversed, so ids still break timestamp ties.
    ordered.sort(key=lambda a: a.created_at, reverse=True)
    return ordered


def _require_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
