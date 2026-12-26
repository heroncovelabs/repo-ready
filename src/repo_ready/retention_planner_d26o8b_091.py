"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into keep and prune sets.  An artifact
is kept when at least one of these rules selects it:

- ``pinned``: the artifact is pinned;
- ``latest``: it is among the ``min_latest`` newest artifacts (the safety
  floor, which is always at least one and counts pinned artifacts too);
- ``hourly``, ``daily``, ``weekly``, ``monthly``: it is the newest artifact of
  one of the N most recent non-empty buckets of that tier.

Buckets are calendar hours, days, ISO weeks (starting Monday) and months in
UTC.  Empty buckets do not use up a tier's count, so a pause in builds never
expires old artifacts, and the plan does not depend on the current time.  Tiers
are evaluated independently: one artifact may satisfy several of them.
Artifacts with equal timestamps are ordered by id, the greater id being newer,
so the plan never depends on input order.

The planner only computes a plan; it never deletes anything.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

_BUCKETS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: tuple(ts.isocalendar()[:2])),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware and is stored as UTC."""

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
    """Number of buckets kept per tier, plus the latest-N safety floor.

    Tier counts may be zero, which disables the tier; ``min_latest`` must be at
    least one.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly"):
            _require_count(name, getattr(self, name))
        _require_count("min_latest", self.min_latest, minimum=1)


@dataclass(frozen=True)
class KeptArtifact:
    """An artifact to keep and the names of every rule that selected it."""

    artifact: Artifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, each ordered newest first."""

    keep: tuple[KeptArtifact, ...]
    prune: tuple[Artifact, ...]

    @property
    def keep_ids(self) -> tuple[str, ...]:
        return tuple(kept.artifact.id for kept in self.keep)

    @property
    def prune_ids(self) -> tuple[str, ...]:
        return tuple(artifact.id for artifact in self.prune)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(kept.artifact.size_bytes for kept in self.keep)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [
                {"id": kept.artifact.id, "reasons": list(kept.reasons)} for kept in self.keep
            ],
            "prune": list(self.prune_ids),
            "reclaimed_bytes": self.reclaimed_bytes,
            "retained_bytes": self.retained_bytes,
        }


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` under ``policy`` and return a verified plan.

    Raises ``TypeError`` for items that are not :class:`Artifact` instances and
    ``ValueError`` for duplicate ids.
    """
    ordered = _newest_first(artifacts)
    reasons: dict[str, list[str]] = {artifact.id: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.id].append("pinned")
    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.id].append("latest")
    for tier, bucket_of in _BUCKETS:
        limit = getattr(policy, tier)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.id].append(tier)

    plan = RetentionPlan(
        keep=tuple(
            KeptArtifact(artifact, tuple(reasons[artifact.id]))
            for artifact in ordered
            if reasons[artifact.id]
        ),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.id]),
    )
    verify_retention_plan(plan, ordered, policy)
    return plan


def verify_retention_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to execute against ``artifacts``.

    Raises :class:`RetentionSafetyError` if a pinned artifact, one of the
    ``policy.min_latest`` newest artifacts, or an artifact the plan also keeps
    is marked for deletion, or if the plan does not cover every artifact
    exactly once.  Protection is derived from ``artifacts``, not from the plan.
    """
    ordered = _newest_first(artifacts)
    protected = {artifact.id for artifact in ordered if artifact.pinned}
    protected.update(artifact.id for artifact in ordered[: policy.min_latest])
    protected.update(plan.keep_ids)

    violations = sorted(protected.intersection(plan.prune_ids))
    if violations:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {', '.join(violations)}"
        )
    planned = [kept.artifact for kept in plan.keep] + list(plan.prune)
    if sorted(planned, key=_age_key, reverse=True) != ordered:
        raise RetentionSafetyError("plan must cover every artifact exactly once")


def _age_key(artifact: Artifact) -> tuple[datetime, str]:
    return (artifact.created_at, artifact.id)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    by_id: dict[str, Artifact] = {}
    for artifact in artifacts:
        if not isinstance(artifact, Artifact):
            raise TypeError(f"expected Artifact, got {type(artifact).__name__}")
        if artifact.id in by_id:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        by_id[artifact.id] = artifact
    return sorted(by_id.values(), key=_age_key, reverse=True)


def _require_count(name: str, value: object, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
