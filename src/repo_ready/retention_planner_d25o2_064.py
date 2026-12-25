"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into a keep set and a prune set.  Nothing is
deleted; the result only describes what may be removed.

An artifact is kept when at least one of these applies:

- ``pinned``: it carries an explicit safety pin;
- ``latest``: it is among the ``keep_latest`` newest artifacts, whatever the
  tier counts are;
- ``hourly``/``daily``/``weekly``/``monthly``: it is the newest artifact of one
  of the N most recent buckets of that tier that contain any artifact.

Buckets are calendar periods in UTC (weeks are ISO weeks, starting Monday).
Timestamps must be timezone-aware and are converted to UTC before bucketing.
No clock is read, so empty periods do not use up a tier's count.  Pinned
artifacts take part in the tiers and the latest-N floor like any other.
Artifacts with the same instant are ordered by name, the first being "newest".
Every plan is checked by ``verify_plan`` before it is returned.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASONS = ("pinned", "latest", "hourly", "daily", "weekly", "monthly")

_BUCKETS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda moment: (moment.date(), moment.hour),
    "daily": lambda moment: moment.date(),
    "weekly": lambda moment: tuple(moment.isocalendar())[:2],
    "monthly": lambda moment: (moment.year, moment.month),
}


class RetentionError(ValueError):
    """Raised when an artifact or retention policy is invalid."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan is unsafe or inconsistent with its inputs."""


@dataclass(frozen=True)
class Artifact:
    """One build artifact, identified by its unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("artifact name must be a non-empty string")
        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.utcoffset() is None
        ):
            raise RetentionError("created_at must be a timezone-aware datetime")
        try:
            self.created_at.astimezone(timezone.utc)
        except OverflowError as exc:
            raise RetentionError("created_at is out of range in UTC") from exc
        _require_count("size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise RetentionError("pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets per tier to keep, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _require_count(field, getattr(self, field))


@dataclass(frozen=True)
class KeptArtifact:
    """A retained artifact and why, with ``reasons`` ordered as in ``REASONS``."""

    artifact: Artifact
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RetentionPlan:
    """Keep and prune sets, each ordered newest first (ties by name)."""

    keep: tuple[KeptArtifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = _newest_first(artifacts)
    reasons = _protection_reasons(ordered, policy)
    prune = tuple(item for item in ordered if item.name not in reasons)
    plan = RetentionPlan(
        keep=tuple(
            KeptArtifact(item, reasons[item.name])
            for item in ordered
            if item.name in reasons
        ),
        prune=prune,
        reclaimed_bytes=sum(item.size_bytes for item in prune),
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise ``RetentionSafetyError`` unless ``plan`` is safe to act on.

    The plan must list every artifact exactly once, unchanged, must not prune a
    pinned or otherwise protected artifact, and must report the exact number of
    bytes its prune set reclaims.
    """
    ordered = _newest_first(artifacts)
    known = {item.name: item for item in ordered}
    planned = [kept.artifact for kept in plan.keep] + list(plan.prune)
    if len(planned) != len(known) or {item.name: item for item in planned} != known:
        raise RetentionSafetyError("plan does not match the artifact inventory")
    protected = _protection_reasons(ordered, policy)
    for item in plan.prune:
        if item.name in protected:
            why = ", ".join(protected[item.name])
            raise RetentionSafetyError(
                f"protected artifact marked for deletion: {item.name!r} ({why})"
            )
    if plan.reclaimed_bytes != sum(item.size_bytes for item in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match the prune set")


def _require_count(field: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{field} must be a non-negative integer")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    """Return the artifacts newest first, rejecting duplicate names."""
    by_name = sorted(artifacts, key=lambda item: item.name)
    for previous, current in zip(by_name, by_name[1:]):
        if previous.name == current.name:
            raise RetentionError(f"duplicate artifact name: {current.name!r}")
    # The sort is stable, so equal instants stay in name order.
    return sorted(by_name, key=_utc, reverse=True)


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _protection_reasons(
    ordered: list[Artifact], policy: RetentionPolicy
) -> dict[str, tuple[str, ...]]:
    """Map each protected artifact name to its reasons; ``ordered`` is newest first."""
    selected: dict[str, set[str]] = {
        "pinned": {item.name for item in ordered if item.pinned},
        "latest": {item.name for item in ordered[: policy.keep_latest]},
    }
    for tier, bucket_of in _BUCKETS.items():
        limit = getattr(policy, tier)
        newest: dict[Hashable, str] = {}
        for item in ordered:
            if len(newest) >= limit:
                break
            newest.setdefault(bucket_of(_utc(item)), item.name)
        selected[tier] = set(newest.values())

    reasons: dict[str, tuple[str, ...]] = {}
    for item in ordered:
        found = tuple(reason for reason in REASONS if item.name in selected[reason])
        if found:
            reasons[item.name] = found
    return reasons
