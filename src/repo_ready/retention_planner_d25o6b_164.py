"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

:func:`plan_retention` splits artifacts into *keep* and *prune* sets using a
:class:`RetentionPolicy` with ``hourly``, ``daily``, ``weekly`` and ``monthly``
counts.  Each rule walks the artifacts newest first and keeps the newest
artifact of each distinct UTC bucket (hour, calendar day, ISO week, calendar
month) until it has kept that many buckets; buckets without artifacts are not
counted.  An artifact kept by several rules lists every reason.

Two safety mechanisms apply regardless of the counts, even when all of them
are zero: pinned artifacts are always kept, and the ``keep_latest`` newest
artifacts form a safety floor that is never pruned.  :func:`verify_plan`
re-checks a plan against those guarantees and :func:`plan_retention` calls it
before returning, so a plan that would delete a protected artifact is never
produced.

All timestamps must be timezone-aware; they are normalized to UTC before
bucketing so artifacts recorded in different offsets share the same buckets.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"

_BucketKey = Callable[[datetime], Hashable]

_BUCKET_KEYS: tuple[tuple[str, _BucketKey], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


class RetentionError(ValueError):
    """Raised for invalid artifacts or policies."""


class RetentionSafetyError(RetentionError):
    """Raised when a plan would prune a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name``.

    ``created_at`` must be timezone-aware and is stored normalized to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise RetentionError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise RetentionError(f"{self.name}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise RetentionError(f"{self.name}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise RetentionError(f"{self.name}: size_bytes must be an integer")
        if self.size_bytes < 0:
            raise RetentionError(f"{self.name}: size_bytes must be non-negative")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per GFS rule plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for rule in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, rule)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionError(f"{rule} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps each
    kept artifact name to the rules that kept it.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected_names(self) -> frozenset[str]:
        """Names kept by the pin or safety-floor guarantees."""
        return frozenset(
            name
            for name, reasons in self.reasons.items()
            if REASON_PINNED in reasons or REASON_LATEST in reasons
        )


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = _newest_first(artifacts)
    reasons: dict[str, list[str]] = {}

    def keep(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            keep(artifact, REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        keep(artifact, REASON_LATEST)
    for rule, bucket_key in _BUCKET_KEYS:
        limit = getattr(policy, rule)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_key(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                keep(artifact, rule)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(rules) for name, rules in reasons.items()},
    )
    verify_plan(ordered, plan, policy)
    return plan


def verify_plan(
    artifacts: Iterable[Artifact], plan: RetentionPlan, policy: RetentionPolicy
) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` endangers any artifact.

    Checks that every artifact is classified exactly once and that no pinned
    artifact and none of the ``keep_latest`` newest artifacts is pruned.
    """
    ordered = _newest_first(artifacts)
    kept = {a.name for a in plan.keep}
    pruned = {a.name for a in plan.prune}
    if kept & pruned:
        raise RetentionSafetyError(
            f"artifacts both kept and pruned: {sorted(kept & pruned)}"
        )
    unclassified = {a.name for a in ordered} - kept - pruned
    if unclassified:
        raise RetentionSafetyError(f"unclassified artifacts: {sorted(unclassified)}")
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    endangered = protected & pruned
    if endangered:
        raise RetentionSafetyError(
            f"protected artifacts marked for deletion: {sorted(endangered)}"
        )


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)
    counts = Counter(a.name for a in ordered)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise RetentionError(f"duplicate artifact names: {duplicates}")
    return ordered
