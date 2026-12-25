"""Plan GFS (hourly/daily/weekly/monthly) retention of build artifacts.

:func:`plan_retention` splits artifacts into a keep set and a prune set.  An
artifact is kept when at least one of these rules applies:

* ``pinned``: it is safety-pinned;
* ``latest``: it is among the ``keep_latest`` newest artifacts (the safety
  floor, which applies even when every tier count is zero);
* ``hourly``, ``daily``, ``weekly``, ``monthly``: it is the newest artifact of
  one of the N most recent *non-empty* buckets of that tier.

Buckets are calendar hours, calendar days, ISO 8601 weeks (Monday to Sunday)
and calendar months, all in UTC.  Timestamps must be timezone-aware; other
offsets are converted to UTC for bucketing.  Tiers are evaluated
independently, over all artifacts including pinned ones.  "Newest" orders by
timestamp and then by id (the greater id counts as newer), so the plan never
depends on input order or on the current time.

Planning only: nothing is deleted.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class RetentionSafetyError(RuntimeError):
    """A plan would delete a pinned or protected artifact, or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """One timestamped build artifact.

    Raises ``TypeError`` for wrongly typed fields and ``ValueError`` for an
    empty id, a naive timestamp or a negative size.
    """

    id: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.id, str):
            raise TypeError("artifact id must be a string")
        if not self.id:
            raise ValueError("artifact id must not be empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"artifact {self.id!r}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.id!r}: created_at must be timezone-aware")
        _require_count(self.size_bytes, f"artifact {self.id!r}: size_bytes")
        if not isinstance(self.pinned, bool):
            raise TypeError(f"artifact {self.id!r}: pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to retain per tier, plus the latest-N safety floor.

    Raises ``TypeError`` for non-integer counts and ``ValueError`` for
    negative ones.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _require_count(getattr(self, name), name)


@dataclass(frozen=True)
class KeptArtifact:
    """A retained artifact and every rule that retains it."""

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
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(kept.artifact.size_bytes for kept in self.keep)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [
                {"id": kept.artifact.id, "reasons": list(kept.reasons)}
                for kept in self.keep
            ],
            "prune": list(self.prune_ids),
            "reclaimed_bytes": self.reclaimed_bytes,
            "retained_bytes": self.retained_bytes,
        }


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    The result is checked with :func:`verify_retention_plan` before it is
    returned.  Raises ``TypeError`` for a wrong policy or artifact type and
    ``ValueError`` for duplicate artifact ids.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    by_id: dict[str, Artifact] = {}
    for artifact in artifacts:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if artifact.id in by_id:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        by_id[artifact.id] = artifact
    ordered = _newest_first(by_id.values())

    reasons: dict[str, list[str]] = {artifact.id: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.id].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.id].append("latest")
    for tier, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        seen: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            bucket = _bucket(tier, artifact.created_at)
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
    verify_retention_plan(plan, policy)
    return plan


def verify_retention_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Check that ``plan`` marks no pinned or protected artifact for deletion.

    Protected artifacts are those in the latest-N floor of ``policy``,
    recomputed here from all artifacts in the plan.  Raises
    :class:`RetentionSafetyError` if a pinned or protected artifact is in the
    prune set, or if an id appears more than once in the plan.
    """
    artifacts = [kept.artifact for kept in plan.keep] + list(plan.prune)
    if len({artifact.id for artifact in artifacts}) != len(artifacts):
        raise RetentionSafetyError("an artifact id appears more than once in the plan")
    floor = {a.id for a in _newest_first(artifacts)[: policy.keep_latest]}
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionSafetyError(
                f"pinned artifact marked for deletion: {artifact.id!r}"
            )
        if artifact.id in floor:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.id!r}"
            )


def _require_count(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must not be negative")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    # Compare instants: datetimes sharing a tzinfo compare by wall clock and
    # ignore ``fold``, which misorders a repeated DST hour.
    return sorted(
        artifacts,
        key=lambda a: (a.created_at.astimezone(timezone.utc), a.id),
        reverse=True,
    )


def _bucket(tier: str, created_at: datetime) -> tuple[int, ...]:
    moment = created_at.astimezone(timezone.utc)
    if tier == "hourly":
        return (moment.year, moment.month, moment.day, moment.hour)
    if tier == "daily":
        return (moment.year, moment.month, moment.day)
    if tier == "weekly":
        iso_year, iso_week, _ = moment.isocalendar()
        return (iso_year, iso_week)
    return (moment.year, moment.month)
