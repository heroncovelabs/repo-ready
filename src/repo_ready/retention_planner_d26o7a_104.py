"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into ``keep`` and ``prune``
sets.  Buckets are computed in UTC:

- hourly: ``(year, month, day, hour)``
- daily: calendar date
- weekly: ISO year and ISO week (weeks start on Monday)
- monthly: ``(year, month)``

For each tier with a count ``N`` the newest artifact in each of the ``N`` most
recent buckets is kept.  Independently of those counts, the following are
always kept:

- every artifact marked ``pinned``;
- the ``min_latest`` newest artifacts (the safety floor), even when all tier
  counts are zero.

The planner never deletes anything itself; it only reports which names to
prune and how many bytes that would reclaim.  ``verify_plan`` re-checks a plan
against its inputs and raises ``RetentionPlanError`` if any protected artifact
was marked for deletion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

TIERS = ("hourly", "daily", "weekly", "monthly")


class RetentionPlanError(ValueError):
    """Raised for invalid inputs or a plan that violates its safety rules."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise RetentionPlanError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise RetentionPlanError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise RetentionPlanError(f"artifact {self.name!r}: size_bytes must be a non-negative int")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention counts per tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in (*TIERS, "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RetentionPlanError(f"{field_name} must be a non-negative int")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: names to keep and names to prune, in newest-first order."""

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    protected: frozenset[str] = field(default_factory=frozenset)


def _bucket_keys(moment: datetime) -> dict[str, tuple[int, ...]]:
    iso_year, iso_week, _ = moment.isocalendar()
    return {
        "hourly": (moment.year, moment.month, moment.day, moment.hour),
        "daily": (moment.year, moment.month, moment.day),
        "weekly": (iso_year, iso_week),
        "monthly": (moment.year, moment.month),
    }


def plan_retention(artifacts: list[Artifact] | tuple[Artifact, ...], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise RetentionPlanError("artifact names must be unique")

    # Newest first; ties broken by name so the result is deterministic.
    ordered = sorted(artifacts, key=lambda a: (a.created_at, a.name), reverse=True)

    keep: set[str] = set()
    protected: set[str] = set()

    for artifact in ordered:
        if artifact.pinned:
            protected.add(artifact.name)
    for artifact in ordered[: policy.min_latest]:
        protected.add(artifact.name)
    keep |= protected

    for tier in TIERS:
        limit = getattr(policy, tier)
        if limit == 0:
            continue
        seen_buckets: list[tuple[int, ...]] = []
        for artifact in ordered:
            bucket = _bucket_keys(artifact.created_at)[tier]
            if bucket in seen_buckets:
                continue
            seen_buckets.append(bucket)
            if len(seen_buckets) > limit:
                break
            keep.add(artifact.name)

    by_name = {a.name: a for a in ordered}
    prune = tuple(a.name for a in ordered if a.name not in keep)
    keep_order = tuple(a.name for a in ordered if a.name in keep)
    reclaimed = sum(by_name[name].size_bytes for name in prune)
    plan = RetentionPlan(keep=keep_order, prune=prune, reclaimed_bytes=reclaimed, protected=frozenset(protected))
    verify_plan(plan, artifacts)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: list[Artifact] | tuple[Artifact, ...]) -> None:
    """Raise ``RetentionPlanError`` if ``plan`` would delete a pinned or protected artifact.

    Also checks that keep and prune partition the inputs and that
    ``reclaimed_bytes`` equals the total size of the prune set.
    """
    by_name = {a.name: a for a in artifacts}
    if set(plan.keep) | set(plan.prune) != set(by_name) or set(plan.keep) & set(plan.prune):
        raise RetentionPlanError("plan keep/prune sets do not partition the artifacts")
    for name in plan.prune:
        if name in plan.protected or by_name[name].pinned:
            raise RetentionPlanError(f"protected artifact {name!r} marked for deletion")
    expected = sum(by_name[name].size_bytes for name in plan.prune)
    if plan.reclaimed_bytes != expected:
        raise RetentionPlanError("reclaimed_bytes does not match pruned artifact sizes")
