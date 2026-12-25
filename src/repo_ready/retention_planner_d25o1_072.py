"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into a keep set and a prune set.  An
artifact is kept when at least one of these rules selects it:

- ``pinned``: the artifact is pinned;
- ``latest``: it is among the ``min_latest`` newest artifacts;
- ``hourly``, ``daily``, ``weekly``, ``monthly``: it is the newest artifact in
  one of the N most recent buckets of that tier, N being the policy's count.

Buckets are UTC clock hours, UTC calendar days, ISO 8601 weeks (starting Monday
00:00 UTC) and UTC calendar months.  Only buckets that contain an artifact use
up a count, so gaps between builds never shorten the history that is kept.
Tiers are evaluated independently and one artifact may satisfy several rules.
Pinned artifacts take part in the other rules like any other artifact.

Artifacts with equal timestamps are ordered by id, the lower id counting as
newer.  The plan depends only on its inputs, never on input order or the
current time.  Nothing is deleted here; callers act on ``plan.prune``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

_BUCKET_KEYS: dict[str, Callable[[datetime], tuple[int, ...]]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: tuple(ts.isocalendar()[:2]),
    "monthly": lambda ts: (ts.year, ts.month),
}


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
    """Bucket counts per tier plus the ``min_latest`` safety floor.

    A count of ``0`` disables its tier.  ``min_latest`` applies regardless of
    the tier counts and defaults to ``1``.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*_BUCKET_KEYS, "min_latest"):
            _require_count(name, getattr(self, name))


@dataclass(frozen=True)
class KeptArtifact:
    """An artifact to keep and the names of every rule that selected it."""

    artifact: Artifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """The keep and prune sets, each ordered newest first."""

    policy: RetentionPolicy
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
        """Total size of the artifacts to prune."""
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        """Total size of the artifacts to keep."""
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
    """Classify ``artifacts`` under ``policy`` and return the verified plan.

    Raises ``TypeError`` for wrongly typed arguments and ``ValueError`` for
    duplicate artifact ids.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    ordered = _newest_first(artifacts)
    reasons = _keep_reasons(ordered, policy)
    plan = RetentionPlan(
        policy=policy,
        keep=tuple(
            KeptArtifact(artifact, tuple(reasons[artifact.id]))
            for artifact in ordered
            if reasons[artifact.id]
        ),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.id]),
    )
    verify_retention_plan(plan, ordered)
    return plan


def verify_retention_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Check ``plan`` against the full ``artifacts`` inventory before deleting.

    Raises :class:`RetentionSafetyError` if the plan does not classify every
    artifact exactly once, or if its prune set contains an artifact that is
    pinned, within the latest-N floor, or selected by a retention tier.
    Protection is recomputed from ``artifacts``, not read from the plan.
    """
    ordered = _newest_first(artifacts)
    planned = [kept.artifact for kept in plan.keep] + list(plan.prune)
    if sorted(a.id for a in planned) != sorted(a.id for a in ordered) or set(
        planned
    ) != set(ordered):
        raise RetentionSafetyError("plan must classify every artifact exactly once")

    reasons = _keep_reasons(ordered, plan.policy)
    violations = [
        f"{artifact_id!r} ({', '.join(reasons[artifact_id])})"
        for artifact_id in plan.prune_ids
        if reasons[artifact_id]
    ]
    if violations:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {', '.join(violations)}"
        )


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    by_id: dict[str, Artifact] = {}
    for artifact in artifacts:
        if not isinstance(artifact, Artifact):
            raise TypeError(f"expected Artifact, got {type(artifact).__name__}")
        if artifact.id in by_id:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        by_id[artifact.id] = artifact
    # Stable sorts: ids stay ascending among equal timestamps.
    by_name = sorted(by_id.values(), key=lambda artifact: artifact.id)
    return sorted(by_name, key=lambda artifact: artifact.created_at, reverse=True)


def _keep_reasons(ordered: list[Artifact], policy: RetentionPolicy) -> dict[str, list[str]]:
    """Map each artifact id to the rules keeping it; ``ordered`` is newest first."""
    reasons: dict[str, list[str]] = {
        artifact.id: ["pinned"] if artifact.pinned else [] for artifact in ordered
    }
    for artifact in ordered[: policy.min_latest]:
        reasons[artifact.id].append("latest")
    for tier, bucket_key in _BUCKET_KEYS.items():
        limit = getattr(policy, tier)
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.id].append(tier)
    return reasons


def _require_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
