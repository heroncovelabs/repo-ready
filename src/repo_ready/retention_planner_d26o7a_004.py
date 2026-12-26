"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into *keep* and *prune* sets using a
:class:`RetentionPolicy` with hourly, daily, weekly and monthly counts:

* Timestamps must be timezone-aware; they are normalized to UTC before being
  bucketed, so artifacts produced in different zones compare correctly.
* For each tier, artifacts are walked newest first and the newest artifact of
  each distinct bucket (UTC hour, UTC day, ISO week, calendar month) is kept
  until that tier's count of buckets is filled.
* Pinned artifacts and the ``keep_latest`` newest artifacts are *protected*:
  they are kept even when every tier count is zero.

Every plan is verified before it is returned: if a protected artifact ever
ended up in the prune set, :class:`RetentionSafetyError` is raised instead.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

TIERS: tuple[str, ...] = ("hourly", "daily", "weekly", "monthly")

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and a size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus a latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*TIERS, "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`; artifact tuples are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [artifact.name for artifact in self.keep],
            "prune": [artifact.name for artifact in self.prune],
            "protected": sorted(self.protected),
            "reasons": {name: list(why) for name, why in self.reasons.items()},
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def _to_utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use timezone-aware datetimes")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if not artifact.name:
            raise ValueError("artifact names must be non-empty")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} must have a non-negative integer size_bytes")


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if the plan prunes anything protected."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} is marked for deletion")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    utc = {artifact.name: _to_utc(artifact) for artifact in items}
    ordered = sorted(items, key=lambda artifact: (utc[artifact.name], artifact.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")
    protected = frozenset(reasons)

    for tier in TIERS:
        count = getattr(policy, tier)
        bucket_key = _BUCKET_KEYS[tier]
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= count:
                break
            key = bucket_key(utc[artifact.name])
            if key not in buckets:
                buckets.add(key)
                mark(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if artifact.name in reasons),
        prune=tuple(artifact for artifact in ordered if artifact.name not in reasons),
        protected=protected,
        reasons={artifact.name: tuple(reasons[artifact.name]) for artifact in ordered if artifact.name in reasons},
    )
    verify_plan(plan)
    return plan
