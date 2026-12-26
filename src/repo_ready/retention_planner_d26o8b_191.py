"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`planRetention` splits a sequence of :class:`Artifact` values into a
keep set and a prune set according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` give how many distinct
  UTC buckets of each granularity keep their newest artifact. Buckets are
  filled from the newest artifact backwards, so a count of ``3`` daily keeps
  the newest artifact of each of the three most recent days that have any
  artifact. Weeks are ISO weeks (Monday to Sunday).
- ``keep_latest`` is a safety floor: the newest ``keep_latest`` artifacts are
  always kept, even when every bucket count is zero.
- Artifacts with ``pinned=True`` are always kept.

Pinned and floor artifacts are *protected*. :func:`verifyRetentionPlan`
checks that no protected artifact appears in the prune set and that keep and
prune partition the input; :func:`planRetention` runs it before returning.

Timestamps must be timezone-aware; they are converted to UTC before
bucketing, so artifacts produced in different zones are compared correctly.
Ties on timestamp are broken by name, so results are fully deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "PERIODS",
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "planRetention",
    "verifyRetentionPlan",
]

# GFS periods in the order their reasons are reported for a kept artifact.
PERIODS = ("hourly", "daily", "weekly", "monthly")

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda moment: (moment.year, moment.month, moment.day, moment.hour),
    "daily": lambda moment: (moment.year, moment.month, moment.day),
    "weekly": lambda moment: moment.isocalendar()[:2],
    "monthly": lambda moment: (moment.year, moment.month),
}


@dataclass(frozen=True)
class Artifact:
    """A build artifact: a unique ``name``, its creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each period to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in (*PERIODS, "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`planRetention`.

    ``keep`` and ``prune`` are ordered newest first. ``reasons`` maps each
    kept artifact's name to why it is kept (``"pinned"``, ``"latest"`` and/or
    the GFS periods that selected it). ``protected`` holds the names of the
    pinned and floor artifacts, which must never be pruned.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    checked: list[Artifact] = []
    names: set[str] = set()
    for artifact in artifacts:
        if not isinstance(artifact, Artifact):
            raise TypeError(f"expected Artifact, got {type(artifact).__name__}")
        if not isinstance(artifact.name, str) or not artifact.name.strip():
            raise ValueError(f"artifact name must be a non-blank string, got {artifact.name!r}")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        if not isinstance(artifact.created_at, datetime) or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} needs a timezone-aware created_at")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be a non-negative integer")
        names.add(artifact.name)
        checked.append(artifact)
    return checked


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def planRetention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = sorted(_validate(artifacts), key=lambda artifact: (_utc(artifact), artifact.name), reverse=True)
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}

    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for period in PERIODS:
        limit = getattr(policy, period)
        bucket_key = _BUCKET_KEYS[period]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(_utc(artifact))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(period)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verifyRetentionPlan(plan, ordered)
    return plan


def verifyRetentionPlan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Raise :class:`AssertionError` if ``plan`` could delete something it must not.

    The plan must keep every pinned artifact and every name in
    ``plan.protected``, and keep and prune must exactly partition
    ``artifacts``.
    """
    pruned = {artifact.name for artifact in plan.prune}
    kept = {artifact.name for artifact in plan.keep}
    unsafe = sorted(
        {artifact.name for artifact in plan.prune if artifact.pinned} | (pruned & plan.protected)
    )
    if unsafe:
        raise AssertionError(f"protected artifacts marked for deletion: {unsafe}")
    if kept & pruned:
        raise AssertionError(f"artifacts both kept and pruned: {sorted(kept & pruned)}")
    expected = {artifact.name for artifact in artifacts}
    if kept | pruned != expected:
        raise AssertionError("keep and prune sets do not cover exactly the given artifacts")
