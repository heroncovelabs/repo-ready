"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits :class:`BuildArtifact` records into a keep set
and a prune set under a :class:`RetentionPolicy`.  An artifact is kept when at
least one rule protects it:

* ``pinned``: the artifact is pinned; pins hold whatever the policy says.
* ``latest``: it is one of the ``min_latest`` newest artifacts (safety floor).
* ``hourly``, ``daily``, ``weekly``, ``monthly``: it is the newest artifact of
  one of the N most recent buckets of that period.

Buckets are calendar periods in UTC; weeks are ISO 8601 weeks, starting on
Monday.  Only buckets that contain an artifact count towards N, so a gap in the
build history never uses up retention.  Rules are evaluated independently over
all artifacts and their results are united: pinning an artifact never causes
another one to be pruned.  Artifacts with equal timestamps rank by ascending
``artifact_id``.

The planner never reads the clock or the filesystem and deletes nothing.  Every
:class:`RetentionPlan` is checked by :func:`verify_plan` on construction, so a
plan that would prune a protected artifact cannot be created.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


class RetentionError(ValueError):
    """Raised for malformed artifacts, policies or planner input."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would prune a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class BuildArtifact:
    """One stored build artifact.

    ``created_at`` must be timezone-aware and is normalized to UTC.  Invalid
    values raise :class:`RetentionError`.
    """

    artifact_id: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id.strip():
            raise RetentionError("artifact_id must be a non-empty string")
        label = f"artifact {self.artifact_id!r}"
        if not isinstance(self.created_at, datetime):
            raise RetentionError(f"{label}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise RetentionError(f"{label}: created_at must be timezone-aware")
        try:
            created_at = self.created_at.astimezone(timezone.utc)
        except OverflowError:
            raise RetentionError(
                f"{label}: created_at is out of range when converted to UTC"
            ) from None
        object.__setattr__(self, "created_at", created_at)
        if not _is_count(self.size_bytes):
            raise RetentionError(f"{label}: size_bytes must be a non-negative integer")
        if not isinstance(self.pinned, bool):
            raise RetentionError(f"{label}: pinned must be a boolean")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "artifact_id": self.artifact_id,
            "created_at": self.created_at.isoformat(),
            "pinned": self.pinned,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each period, and how many newest artifacts, to keep.

    Every count must be a non-negative integer; ``0`` disables that rule.
    ``min_latest`` defaults to 1 so that a policy never empties a store unless
    the floor is explicitly disabled.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if not _is_count(getattr(self, name)):
                raise RetentionError(f"policy {name} must be a non-negative integer")


@dataclass(frozen=True)
class KeptArtifact:
    """A kept artifact and the rules protecting it, in evaluation order."""

    artifact: BuildArtifact
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {**self.artifact.to_dict(), "reasons": list(self.reasons)}


@dataclass(frozen=True)
class RetentionPlan:
    """A verified keep/prune classification, each side ordered newest first.

    Construction raises :class:`RetentionSafetyError` for an unsafe plan.
    """

    policy: RetentionPolicy
    keep: tuple[KeptArtifact, ...]
    prune: tuple[BuildArtifact, ...]

    def __post_init__(self) -> None:
        verify_plan(self)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts to prune."""
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        """Total size of the artifacts to keep."""
        return sum(kept.artifact.size_bytes for kept in self.keep)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "keep": [kept.to_dict() for kept in self.keep],
            "prune": [artifact.to_dict() for artifact in self.prune],
            "reclaimed_bytes": self.reclaimed_bytes,
            "retained_bytes": self.retained_bytes,
        }


def plan_retention(
    artifacts: Iterable[BuildArtifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    The result does not depend on input order, and no artifacts yield an empty
    plan.  Raises :class:`RetentionError` for a wrong policy or artifact type
    and for duplicate artifact ids.
    """
    if not isinstance(policy, RetentionPolicy):
        raise RetentionError(f"expected RetentionPolicy, got {type(policy).__name__}")
    by_id: dict[str, BuildArtifact] = {}
    for artifact in artifacts:
        if not isinstance(artifact, BuildArtifact):
            raise RetentionError(f"expected BuildArtifact, got {type(artifact).__name__}")
        if artifact.artifact_id in by_id:
            raise RetentionError(f"duplicate artifact id: {artifact.artifact_id!r}")
        by_id[artifact.artifact_id] = artifact

    ordered = _newest_first(by_id.values())
    reasons = _protection_reasons(ordered, policy)
    return RetentionPlan(
        policy=policy,
        keep=tuple(
            KeptArtifact(artifact, reasons[artifact.artifact_id])
            for artifact in ordered
            if artifact.artifact_id in reasons
        ),
        prune=tuple(
            artifact for artifact in ordered if artifact.artifact_id not in reasons
        ),
    )


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` unless ``plan`` is safe to execute.

    Protection is recomputed from the plan's own artifacts and policy rather
    than trusted from the recorded reasons.  Every artifact must be listed
    exactly once, and no pruned artifact may be protected by any rule.
    """
    artifacts = [kept.artifact for kept in plan.keep] + list(plan.prune)
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.artifact_id in seen:
            raise RetentionSafetyError(
                f"artifact {artifact.artifact_id!r} is listed more than once"
            )
        seen.add(artifact.artifact_id)

    reasons = _protection_reasons(_newest_first(artifacts), plan.policy)
    violations = [
        f"{artifact.artifact_id!r} ({', '.join(reasons[artifact.artifact_id])})"
        for artifact in plan.prune
        if artifact.artifact_id in reasons
    ]
    if violations:
        raise RetentionSafetyError(
            f"plan would prune protected artifact(s): {'; '.join(violations)}"
        )


def _is_count(value: object) -> bool:
    """Return whether ``value`` is a non-negative integer, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _newest_first(artifacts: Iterable[BuildArtifact]) -> list[BuildArtifact]:
    """Sort by descending timestamp, then ascending artifact id."""
    by_id = sorted(artifacts, key=lambda artifact: artifact.artifact_id)
    return sorted(by_id, key=lambda artifact: artifact.created_at, reverse=True)


def _hour_bucket(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month, moment.day)


def _week_bucket(moment: datetime) -> tuple[int, ...]:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_bucket(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month)


def _bucket_winners(
    ordered: list[BuildArtifact],
    bucket_of: Callable[[datetime], tuple[int, ...]],
    count: int,
) -> list[BuildArtifact]:
    """Return the newest artifact of each of the ``count`` most recent buckets."""
    winners: dict[tuple[int, ...], BuildArtifact] = {}
    for artifact in ordered:
        winners.setdefault(bucket_of(artifact.created_at), artifact)
    return list(winners.values())[:count]


def _protection_reasons(
    ordered: list[BuildArtifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact id to the rules that protect it.

    ``ordered`` must be sorted newest first; unprotected ids are absent.
    """
    protected_by_rule = (
        (REASON_PINNED, [artifact for artifact in ordered if artifact.pinned]),
        (REASON_LATEST, ordered[: policy.min_latest]),
        ("hourly", _bucket_winners(ordered, _hour_bucket, policy.hourly)),
        ("daily", _bucket_winners(ordered, _day_bucket, policy.daily)),
        ("weekly", _bucket_winners(ordered, _week_bucket, policy.weekly)),
        ("monthly", _bucket_winners(ordered, _month_bucket, policy.monthly)),
    )
    reasons: dict[str, tuple[str, ...]] = {}
    for reason, protected in protected_by_rule:
        for artifact in protected:
            previous = reasons.get(artifact.artifact_id, ())
            reasons[artifact.artifact_id] = (*previous, reason)
    return reasons
