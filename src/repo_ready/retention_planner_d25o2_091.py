"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each artifact has a unique ``name``, a timezone-aware ``created_at`` timestamp
and a ``size_bytes``.  Timestamps are normalized to UTC before bucketing, so
artifacts recorded in different offsets compare and group consistently.

:func:`plan_retention` walks the artifacts from newest to oldest and, for each
of the hourly, daily, weekly (ISO week) and monthly periods, keeps the newest
artifact of each of the ``N`` most recent buckets that contain an artifact.

Two safety rules apply regardless of the period counts, even when all are zero:

* every ``pinned`` artifact is kept, and
* the ``keep_latest`` newest artifacts are kept (the safety floor).

Everything else is pruned.  The resulting :class:`RetentionPlan` reports the
bytes reclaimed by pruning and is checked by :func:`verify_plan`, which raises
if a pinned or protected artifact was ever marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each period to keep, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The keep/prune split, newest first, with the reasons each kept artifact survives."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected_names(self) -> frozenset[str]:
        """Names kept because they are pinned or inside the latest-N floor."""
        return frozenset(
            name
            for name, reasons in self.reasons.items()
            if "pinned" in reasons or "latest" in reasons
        )


_BUCKET_KEYS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: (ts.year, ts.month, ts.day)),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _to_utc(artifact: Artifact) -> datetime:
    created_at = artifact.created_at
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return created_at.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if not artifact.name:
            raise ValueError("artifact name must be non-empty")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size")
        seen.add(artifact.name)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    utc = {artifact.name: _to_utc(artifact) for artifact in items}
    ordered = sorted(items, key=lambda a: (utc[a.name], a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")

    for period, bucket_key in _BUCKET_KEYS:
        remaining = getattr(policy, period)
        last_bucket: Hashable = None
        for artifact in ordered:
            if remaining == 0:
                break
            bucket = bucket_key(utc[artifact.name])
            if bucket != last_bucket:
                mark(artifact, period)
                last_bucket = bucket
                remaining -= 1

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan, items, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` would delete a pinned or protected artifact."""
    items = list(artifacts)
    newest = sorted(items, key=lambda a: (_to_utc(a), a.name), reverse=True)
    required = {a.name for a in items if a.pinned}
    required.update(a.name for a in newest[: policy.keep_latest])

    pruned = {a.name for a in plan.prune}
    violations = sorted(required & pruned)
    if violations:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {violations}")
    if pruned & {a.name for a in plan.keep}:
        raise RetentionSafetyError("artifact is both kept and pruned")
    if len(plan.keep) + len(plan.prune) != len(items):
        raise RetentionSafetyError("plan does not account for every artifact")
