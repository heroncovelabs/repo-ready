"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

Each artifact has a unique ``name``, a timezone-aware ``created_at`` timestamp,
a ``size_bytes`` and an optional ``pinned`` flag.  A :class:`RetentionPolicy`
sets how many hourly, daily, weekly and monthly buckets to keep, plus a
``keep_latest`` safety floor.

Buckets are computed in UTC: an hour bucket is the calendar hour, a day the
calendar date, a week the ISO year and week (Monday to Sunday), and a month the
calendar month.  For every rule, artifacts are scanned newest first and the
newest artifact of each not-yet-seen bucket is kept until the rule's count is
reached, as in restic or borg.

Regardless of the counts, pinned artifacts and the ``keep_latest`` newest
artifacts are always kept.  :func:`plan_retention` checks the resulting plan
with :func:`verify_plan` and raises :class:`RetentionSafetyError` if any
pinned or protected artifact would be pruned.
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

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each period to keep, plus a latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for rule in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, rule) < 0:
                raise ValueError(f"{rule} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The keep and prune sets, newest first, with the reasons for each keep."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [artifact.name for artifact in self.keep],
            "prune": [artifact.name for artifact in self.prune],
            "reasons": {name: list(reasons) for name, reasons in self.reasons.items()},
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def _hour_key(moment: datetime) -> Hashable:
    return (moment.date(), moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_BUCKET_RULES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda a: (-a.created_at.timestamp(), a.name))
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for rule, bucket_key in _BUCKET_RULES:
        limit = getattr(policy, rule)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in seen:
                seen.add(key)
                reasons[artifact.name].append(rule)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise :class:`RetentionSafetyError` if the plan prunes protected artifacts."""
    everything = sorted(plan.keep + plan.prune, key=lambda a: (-a.created_at.timestamp(), a.name))
    protected = {a.name for a in everything[: policy.keep_latest]}
    for artifact in plan.prune:
        if artifact.pinned:
            raise RetentionSafetyError(f"pinned artifact {artifact.name!r} marked for deletion")
        if artifact.name in protected:
            raise RetentionSafetyError(
                f"protected artifact {artifact.name!r} marked for deletion"
            )
