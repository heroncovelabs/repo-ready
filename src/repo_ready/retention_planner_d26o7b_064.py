"""GFS-style retention planning for timestamped build artifacts.

``plan_retention`` classifies artifacts into a keep set and a prune set using
grandfather-father-son buckets (hourly, daily, weekly, monthly), all evaluated
in UTC:

- for each granularity the newest ``N`` distinct buckets are kept, and within
  each kept bucket the newest artifact is kept;
- the newest ``min_latest`` artifacts are always kept (safety floor), even when
  every retention count is zero;
- pinned artifacts are always kept, regardless of age or counts.

Timestamps must be timezone-aware; they are normalised to UTC.  Naive
datetimes are rejected rather than guessed at.  The plan reports the bytes that
pruning would reclaim, and ``verify_plan`` asserts that no pinned or protected
artifact is marked for deletion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "RetentionPlanError",
    "plan_retention",
    "verify_plan",
]


class RetentionPlanError(ValueError):
    """Raised for invalid artifacts, policies, or plans."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``timestamp`` must be timezone-aware.  ``size_bytes`` is the on-disk size
    that pruning would reclaim.  ``pinned`` artifacts are never pruned.
    """

    name: str
    timestamp: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionPlanError("artifact name must be a non-empty string")
        if not isinstance(self.timestamp, datetime):
            raise RetentionPlanError(f"artifact {self.name!r}: timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise RetentionPlanError(
                f"artifact {self.name!r}: timestamp must be timezone-aware"
            )
        if not isinstance(self.size_bytes, int) or isinstance(self.size_bytes, bool):
            raise RetentionPlanError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise RetentionPlanError(f"artifact {self.name!r}: size_bytes must be >= 0")
        if not isinstance(self.pinned, bool):
            raise RetentionPlanError(f"artifact {self.name!r}: pinned must be a bool")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise RetentionPlanError(f"{field_name} must be an int")
            if value < 0:
                raise RetentionPlanError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning.  ``keep`` and ``prune`` are newest-first.

    ``reasons`` maps each kept artifact name to the sorted list of rules that
    protected it (``pinned``, ``latest``, ``hourly``, ``daily``, ``weekly``,
    ``monthly``).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)


def _to_utc(artifact: Artifact) -> datetime:
    return artifact.timestamp.astimezone(timezone.utc)


def _bucket_key(granularity: str, ts: datetime) -> tuple[int, ...]:
    if granularity == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if granularity == "daily":
        return (ts.year, ts.month, ts.day)
    if granularity == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    if granularity == "monthly":
        return (ts.year, ts.month)
    raise RetentionPlanError(f"unknown granularity {granularity!r}")


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise RetentionPlanError("artifact names must be unique")

    # Newest first; name breaks ties so output is deterministic.
    ordered = sorted(items, key=lambda a: (_to_utc(a), a.name), reverse=True)

    reasons: dict[str, set[str]] = {}

    def protect(artifact: Artifact, rule: str) -> None:
        reasons.setdefault(artifact.name, set()).add(rule)

    for artifact in ordered:
        if artifact.pinned:
            protect(artifact, "pinned")

    for artifact in ordered[: policy.min_latest]:
        protect(artifact, "latest")

    for granularity, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        if count == 0:
            continue
        seen: list[tuple[int, ...]] = []
        for artifact in ordered:
            key = _bucket_key(granularity, _to_utc(artifact))
            if key in seen:
                continue
            if len(seen) >= count:
                break
            seen.append(key)
            # First artifact seen in this bucket is the newest one.
            protect(artifact, granularity)

    keep: list[Artifact] = []
    prune: list[Artifact] = []
    kept_reasons: dict[str, tuple[str, ...]] = {}
    for artifact in ordered:
        if artifact.name in reasons:
            keep.append(artifact)
            kept_reasons[artifact.name] = tuple(sorted(reasons[artifact.name]))
        else:
            prune.append(artifact)

    plan = RetentionPlan(keep=tuple(keep), prune=tuple(prune), reasons=kept_reasons)
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionPlanError`` if any protected artifact is marked for pruning."""
    kept_names = {a.name for a in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionPlanError(f"pinned artifact {artifact.name!r} marked for pruning")
        if artifact.name in kept_names or artifact.name in plan.reasons:
            raise RetentionPlanError(f"protected artifact {artifact.name!r} marked for pruning")
