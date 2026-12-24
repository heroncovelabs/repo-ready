"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set; it only
plans and never touches the filesystem.  An artifact is kept when any of these
apply:

- ``pinned``: it is flagged as pinned;
- ``latest``: it is among the newest ``min_latest`` artifacts (safety floor);
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact in one
  of the newest N buckets of that tier.

Buckets are computed in UTC (weeks are ISO 8601 weeks).  Only buckets that
contain at least one artifact count towards N, so no current time is needed.
Tiers are evaluated independently over all artifacts, pinned ones included.
Artifacts with equal timestamps are ranked by name, the smallest name counting
as newest, so the same inputs always produce the same ``RetentionPlan``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda t: (t.year, t.month, t.day, t.hour)),
    ("daily", lambda t: (t.year, t.month, t.day)),
    ("weekly", lambda t: tuple(t.isocalendar())[:2]),
    ("monthly", lambda t: (t.year, t.month)),
)


class RetentionError(ValueError):
    """Raised when an artifact or retention policy is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


def _require_count(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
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
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.utcoffset() is None
        ):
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
    """How many buckets per tier to keep, plus the latest-N safety floor."""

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
    """A retained artifact and why, with ``reasons`` ordered as in ``REASONS``."""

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
    """Classify ``artifacts`` under ``policy`` and return a verified plan."""
    ordered = _newest_first(artifacts)
    reasons = _protections(ordered, policy)
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(
        keep=tuple(
            KeptArtifact(a, reasons[a.name]) for a in ordered if a.name in reasons
        ),
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_retention_plan(plan, ordered, policy)
    return plan


def verify_retention_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Check that ``plan`` is safe to execute for ``artifacts`` under ``policy``.

    Raises ``RetentionSafetyError`` if a pinned or otherwise protected artifact
    is marked for pruning, if the keep and prune sets do not cover every
    artifact exactly once, or if ``reclaimed_bytes`` is wrong.
    """
    ordered = _newest_first(artifacts)
    protected = _protections(ordered, policy)
    by_name = {a.name: a for a in ordered}

    for artifact in plan.prune:
        if artifact.pinned or artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {artifact.name!r}"
            )

    planned = [k.artifact for k in plan.keep] + list(plan.prune)
    if len(planned) != len(by_name) or {a.name: a for a in planned} != by_name:
        raise RetentionSafetyError("plan does not match the artifacts")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return ``artifacts`` newest first, rejecting duplicate names."""
    ordered = sorted(artifacts, key=lambda a: a.name)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.name == current.name:
            raise RetentionError(f"duplicate artifact name: {current.name!r}")
    # The sort is stable, so equal timestamps stay in name order.
    ordered.sort(key=lambda a: a.created_at.astimezone(timezone.utc), reverse=True)
    return ordered


def _protections(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact name to its reasons."""
    found: dict[str, set[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            found.setdefault(artifact.name, set()).add("pinned")
    for artifact in ordered[: policy.min_latest]:
        found.setdefault(artifact.name, set()).add("latest")

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                found.setdefault(artifact.name, set()).add(tier)

    return {
        name: tuple(reason for reason in REASONS if reason in reasons)
        for name, reasons in found.items()
    }
