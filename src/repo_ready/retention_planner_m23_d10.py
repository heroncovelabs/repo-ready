"""GFS (grandfather-father-son) retention planner for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets:

- every pinned artifact is kept;
- the newest ``keep_latest`` artifacts are kept as a safety floor;
- for each of the hourly, daily, weekly and monthly rules, the newest artifact
  of each of the most recent ``N`` buckets that contain artifacts is kept.

Buckets are computed in UTC: hours and days by calendar, weeks by ISO week
(Monday to Sunday) and months by calendar month. Timestamps must be
timezone-aware; naive datetimes are rejected rather than guessed at. Rules are
evaluated independently, so one artifact may be kept for several reasons.

Pinned and latest-N artifacts are "protected". ``verify_plan`` checks that
the plan is a partition of the input and that no protected artifact is ever
marked for deletion; ``plan_retention`` runs it before returning.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    reclaimed_bytes: int


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


def _to_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"timestamp must be timezone-aware: {moment!r}")
    return moment.astimezone(timezone.utc)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


BucketKey = Callable[[datetime], Hashable]

_RULES: tuple[tuple[str, BucketKey], ...] = (
    (REASON_HOURLY, _hour_bucket),
    (REASON_DAILY, _day_bucket),
    (REASON_WEEKLY, _week_bucket),
    (REASON_MONTHLY, _month_bucket),
)


def _validate(artifacts: list[Artifact], policy: RetentionPolicy) -> None:
    for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
        if getattr(policy, field) < 0:
            raise ValueError(f"policy.{field} must be >= 0")
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.size_bytes < 0:
            raise ValueError(f"negative size for artifact {artifact.name!r}")


def _newest_per_bucket(
    newest_first: list[tuple[datetime, Artifact]], key: BucketKey, count: int
) -> list[Artifact]:
    """Return the newest artifact of each of the ``count`` most recent buckets."""
    picked: list[Artifact] = []
    seen: set[Hashable] = set()
    for moment, artifact in newest_first:
        if len(picked) >= count:
            break
        bucket = key(moment)
        if bucket not in seen:
            seen.add(bucket)
            picked.append(artifact)
    return picked


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    items = list(artifacts)
    _validate(items, policy)
    newest_first = sorted(
        ((_to_utc(a.created_at), a) for a in items),
        key=lambda pair: (pair[0], pair[1].name),
        reverse=True,
    )

    reasons: dict[str, list[str]] = {a.name: [] for a in items}
    for artifact in items:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for _, artifact in newest_first[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)
    for reason, key in _RULES:
        count = getattr(policy, reason)
        for artifact in _newest_per_bucket(newest_first, key, count):
            reasons[artifact.name].append(reason)

    ordered = [artifact for _, artifact in newest_first]
    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(r) for name, r in reasons.items() if r},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan, items, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise ``RetentionSafetyError`` if the plan could delete protected data."""
    items = list(artifacts)
    keep_names = {a.name for a in plan.keep}
    prune_names = {a.name for a in plan.prune}
    if keep_names & prune_names:
        raise RetentionSafetyError(
            f"artifacts both kept and pruned: {sorted(keep_names & prune_names)}"
        )
    if keep_names | prune_names != {a.name for a in items}:
        raise RetentionSafetyError("plan does not cover exactly the input artifacts")

    latest = sorted(
        items, key=lambda a: (_to_utc(a.created_at), a.name), reverse=True
    )[: policy.keep_latest]
    protected = {a.name for a in items if a.pinned} | {a.name for a in latest}
    deleted = sorted(protected & prune_names)
    if deleted:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {deleted}")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed bytes do not match the prune set")
