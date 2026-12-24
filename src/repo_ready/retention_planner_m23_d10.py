"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into a keep set and a prune set.  An
artifact is kept when at least one of these rules selects it:

* ``pinned``: the artifact is pinned;
* ``latest``: it is among the ``keep_latest`` newest artifacts (safety floor);
* ``hourly``, ``daily``, ``weekly``, ``monthly``: it is the newest artifact in
  one of the N most recent buckets of that tier that hold any artifact.

Buckets are calendar hours, days, ISO 8601 weeks (starting Monday) and months in
UTC.  They are counted from the artifacts themselves, never from the clock, so
empty periods do not use up a count.  Pinned artifacts take part in bucket and
latest-N selection like any other.  Artifacts are ordered newest first, equal
timestamps by ascending id, so the plan never depends on input order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class RetentionSafetyError(RuntimeError):
    """A plan would delete a protected artifact or misreports its contents."""


def _check_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must not be negative")


@dataclass(frozen=True)
class Artifact:
    """A build artifact; ``created_at`` must be timezone-aware."""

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
        _check_count(f"artifact {self.id!r}: size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise TypeError(f"artifact {self.id!r}: pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets per tier to keep, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _check_count(name, getattr(self, name))


@dataclass(frozen=True)
class RetentionDecision:
    """One artifact and the rules that keep it (none means prune)."""

    artifact: Artifact
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.artifact.id,
            "created_at": self.artifact.created_at.astimezone(timezone.utc).isoformat(),
            "size_bytes": self.artifact.size_bytes,
            "pinned": self.artifact.pinned,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune decisions, each ordered newest first."""

    keep: tuple[RetentionDecision, ...]
    prune: tuple[RetentionDecision, ...]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(decision.artifact.size_bytes for decision in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(decision.artifact.size_bytes for decision in self.keep)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [decision.to_dict() for decision in self.keep],
            "prune": [decision.to_dict() for decision in self.prune],
            "reclaimed_bytes": self.reclaimed_bytes,
            "retained_bytes": self.retained_bytes,
        }


_TIERS: tuple[tuple[str, Callable[[datetime], tuple[int, ...]]], ...] = (
    ("hourly", lambda t: (t.year, t.month, t.day, t.hour)),
    ("daily", lambda t: (t.year, t.month, t.day)),
    ("weekly", lambda t: tuple(t.isocalendar())[:2]),
    ("monthly", lambda t: (t.year, t.month)),
)


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Validate the collection and return it in the canonical order."""
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if artifact.id in seen:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        seen.add(artifact.id)
    items.sort(key=lambda a: a.id)
    # Stable sort keeps ascending ids among equal instants.
    items.sort(key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True)
    return items


def _keep_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, list[str]]:
    """Map each artifact id to the rules that keep it, in a fixed rule order."""
    reasons: dict[str, list[str]] = {artifact.id: [] for artifact in ordered}
    for index, artifact in enumerate(ordered):
        if artifact.pinned:
            reasons[artifact.id].append("pinned")
        if index < policy.keep_latest:
            reasons[artifact.id].append("latest")
    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[tuple[int, ...]] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.id].append(tier)
    return reasons


def verify_retention_plan(
    plan: RetentionPlan,
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
) -> None:
    """Check ``plan`` against the artifacts and policy it claims to cover.

    Raises :class:`RetentionSafetyError` if a pinned or otherwise protected
    artifact is marked for deletion, or if the keep and prune sets do not hold
    every input artifact exactly once and unchanged.
    """
    ordered = _newest_first(artifacts)
    by_id = {artifact.id: artifact for artifact in ordered}
    planned = [decision.artifact for decision in (*plan.keep, *plan.prune)]
    if len(planned) != len(by_id) or {a.id: a for a in planned} != by_id:
        raise RetentionSafetyError("plan does not match the input artifacts")
    reasons = _keep_reasons(ordered, policy)
    for decision in plan.prune:
        artifact_id = decision.artifact.id
        if reasons[artifact_id]:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact_id!r} "
                f"({', '.join(reasons[artifact_id])})"
            )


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
    ordered = _newest_first(artifacts)
    reasons = _keep_reasons(ordered, policy)
    decisions = [RetentionDecision(a, tuple(reasons[a.id])) for a in ordered]
    plan = RetentionPlan(
        keep=tuple(d for d in decisions if d.reasons),
        prune=tuple(d for d in decisions if not d.reasons),
    )
    verify_retention_plan(plan, ordered, policy)
    return plan
