"""GFS retention planner for timestamped build artifacts.

Artifacts are classified into *keep* and *prune* sets using a
grandfather-father-son (GFS) scheme: for each of the hourly, daily, weekly and
monthly tiers the newest artifact in each of the most recent N distinct
buckets is kept.  Buckets are computed in UTC (weeks follow ISO 8601), so
timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.

Two safety rules apply regardless of the tier counts:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts are always kept (the safety floor).

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact is never handed out.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

TIERS = ("hourly", "daily", "weekly", "monthly")

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: (ts.year, ts.month, ts.day),
    "weekly": lambda ts: tuple(ts.isocalendar())[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per tier, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*TIERS, "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; both lists are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``.

    ``reasons`` maps each kept artifact name to the rules that retained it
    (``"pinned"``, ``"latest"`` or a tier name).  Raises ``ValueError`` for
    duplicate names, naive timestamps or negative sizes.
    """
    ordered = sorted(_validated(artifacts), key=lambda a: (a.created_at, a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def retain(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            retain(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        retain(artifact, "latest")

    for tier in TIERS:
        limit = getattr(policy, tier)
        bucket_key = _BUCKET_KEYS[tier]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                retain(artifact, tier)

    protected = frozenset(
        artifact.name
        for index, artifact in enumerate(ordered)
        if artifact.pinned or index < policy.keep_latest
    )
    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``AssertionError`` if ``plan`` would delete a pinned or protected artifact."""
    keep_names = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise AssertionError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in plan.protected:
            raise AssertionError(f"protected artifact {artifact.name!r} marked for deletion")
        if artifact.name in keep_names:
            raise AssertionError(f"artifact {artifact.name!r} is both kept and pruned")
    missing = plan.protected - keep_names
    if missing:
        raise AssertionError(f"protected artifacts not kept: {sorted(missing)}")


def _validated(artifacts: Iterable[Artifact]) -> list[Artifact]:
    result: list[Artifact] = []
    names: set[str] = set()
    for artifact in artifacts:
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        ts = artifact.created_at
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")
        names.add(artifact.name)
        result.append(artifact)
    return result
