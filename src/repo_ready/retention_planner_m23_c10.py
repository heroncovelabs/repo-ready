"""Plan GFS (grandfather-father-son) retention of timestamped build artifacts.

:func:`plan_retention` splits artifacts into a keep set and a prune set.  An
artifact is kept when at least one of these rules protects it:

* ``pinned``: the artifact is safety-pinned;
* ``latest``: it is among the ``keep_latest`` newest artifacts (the safety floor);
* ``hourly`` / ``daily`` / ``weekly`` / ``monthly``: it is the newest artifact of
  one of the most recent ``N`` non-empty buckets of that tier.

Buckets are computed in UTC: clock hours, calendar days, ISO 8601 weeks (Monday
to Sunday) and calendar months.  "Most recent" is relative to the artifacts
themselves, never to the current time.  The tiers are evaluated independently,
and pinned artifacts take part in them like any other artifact.

Artifacts are ordered newest first, ties broken by ascending id, so the plan
does not depend on input order.  Nothing is deleted; this module only plans.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from datetime import datetime, timezone


class RetentionSafetyError(RuntimeError):
    """A retention plan would delete a protected artifact or is inconsistent."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact.

    Raises ``TypeError`` for wrongly typed fields and ``ValueError`` for an
    empty id, a naive ``created_at`` or a negative ``size_bytes``.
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
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.id!r}: size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.id!r}: size_bytes must not be negative")
        if not isinstance(self.pinned, bool):
            raise TypeError(f"artifact {self.id!r}: pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each tier to keep, plus the latest-N safety floor.

    Raises ``TypeError`` for non-integer counts and ``ValueError`` for negative ones.
    """

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field.name} must be an integer")
            if value < 0:
                raise ValueError(f"{field.name} must not be negative")


@dataclass(frozen=True)
class RetentionDecision:
    """A kept artifact and the rules that protect it."""

    artifact: Artifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """The keep and prune sets, each ordered newest first."""

    keep: tuple[RetentionDecision, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int

    @property
    def keep_ids(self) -> tuple[str, ...]:
        return tuple(decision.artifact.id for decision in self.keep)

    @property
    def prune_ids(self) -> tuple[str, ...]:
        return tuple(artifact.id for artifact in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [
                {"id": decision.artifact.id, "reasons": list(decision.reasons)}
                for decision in self.keep
            ],
            "prune": list(self.prune_ids),
            "reclaimed_bytes": self.reclaimed_bytes,
        }


_TIERS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", lambda at: (at.year, at.month, at.day, at.hour)),
    ("daily", lambda at: (at.year, at.month, at.day)),
    ("weekly", lambda at: tuple(at.isocalendar())[:2]),
    ("monthly", lambda at: (at.year, at.month)),
)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Validate ``artifacts`` and sort them newest first, then by id."""
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if artifact.id in seen:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        seen.add(artifact.id)
    items.sort(key=lambda artifact: artifact.id)
    # The sort is stable, so equal timestamps stay in id order.
    items.sort(key=lambda artifact: artifact.created_at.astimezone(timezone.utc), reverse=True)
    return items


def _protection_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, list[str]]:
    """Map the id of each protected artifact to the rules that protect it."""
    reasons: dict[str, list[str]] = {}
    for position, artifact in enumerate(ordered):
        if artifact.pinned:
            reasons.setdefault(artifact.id, []).append("pinned")
        if position < policy.keep_latest:
            reasons.setdefault(artifact.id, []).append("latest")
    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons.setdefault(artifact.id, []).append(tier)
    return reasons


def verify_retention_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to apply to ``artifacts`` under ``policy``.

    Raises :class:`RetentionSafetyError` if a pinned or otherwise protected
    artifact is marked for deletion, if the keep and prune sets do not cover
    every artifact exactly once, or if ``reclaimed_bytes`` is wrong.
    """
    ordered = _newest_first(artifacts)
    by_id = {artifact.id: artifact for artifact in ordered}
    protected = _protection_reasons(ordered, policy)
    for artifact in plan.prune:
        current = by_id.get(artifact.id)
        if artifact.pinned or (current is not None and current.id in protected):
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.id!r}"
            )
    planned = [decision.artifact for decision in plan.keep] + list(plan.prune)
    if len(planned) != len(by_id) or {a.id: a for a in planned} != by_id:
        raise RetentionSafetyError("plan must cover every artifact exactly once")
    if plan.reclaimed_bytes != sum(artifact.size_bytes for artifact in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    The returned plan has passed :func:`verify_retention_plan`.  Raises
    ``TypeError`` for a non-:class:`Artifact` entry or a non-policy ``policy``
    and ``ValueError`` for duplicate ids.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    ordered = _newest_first(artifacts)
    reasons = _protection_reasons(ordered, policy)
    prune = tuple(artifact for artifact in ordered if artifact.id not in reasons)
    plan = RetentionPlan(
        keep=tuple(
            RetentionDecision(artifact, tuple(reasons[artifact.id]))
            for artifact in ordered
            if artifact.id in reasons
        ),
        prune=prune,
        reclaimed_bytes=sum(artifact.size_bytes for artifact in prune),
    )
    verify_retention_plan(plan, ordered, policy)
    return plan
