"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into *keep* and *prune* sets using a
:class:`RetentionPolicy` with configurable hourly, daily, weekly and monthly
counts.  Timestamps must be timezone-aware; they are normalized to UTC before
bucketing so that the same instant always lands in the same bucket:

* hourly buckets are UTC calendar hours,
* daily buckets are UTC calendar days,
* weekly buckets are ISO-8601 weeks (Monday to Sunday, UTC),
* monthly buckets are UTC calendar months.

For each granularity with a count of ``N``, the newest artifact of each of the
``N`` most recent buckets that contain artifacts is kept.  Independently of
those counts, two safety rules always apply:

* pinned artifacts are never pruned, and
* the ``keep_latest`` newest artifacts are never pruned.

Every plan is checked by :func:`verify_plan` before it is returned, so a plan
that would delete a pinned or protected artifact raises
:class:`RetentionSafetyError` instead of being handed to a caller.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

GRANULARITIES = ("hourly", "daily", "weekly", "monthly")

_BUCKET_KEYS: dict[str, Callable[[datetime], Hashable]] = {
    "hourly": lambda ts: (ts.year, ts.month, ts.day, ts.hour),
    "daily": lambda ts: ts.date(),
    "weekly": lambda ts: ts.isocalendar()[:2],
    "monthly": lambda ts: (ts.year, ts.month),
}

PINNED = "pinned"
LATEST = "latest"


class RetentionSafetyError(AssertionError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a unique name, creation time and size in bytes."""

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

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets to keep per granularity, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in (*GRANULARITIES, "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of :func:`plan_retention`.

    ``keep`` and ``prune`` are ordered newest first.  ``reasons`` maps the name
    of every kept artifact to the rules that retained it (granularities,
    ``"pinned"`` and/or ``"latest"``).
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def protected_names(self) -> frozenset[str]:
        """Names kept by a safety rule (pinned or latest-N floor)."""
        return frozenset(
            name for name, why in self.reasons.items() if PINNED in why or LATEST in why
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [artifact.name for artifact in self.keep],
            "prune": [artifact.name for artifact in self.prune],
            "reasons": {name: list(why) for name, why in self.reasons.items()},
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    ordered = sorted(artifacts, key=lambda artifact: artifact.name)
    ordered.sort(key=lambda artifact: artifact.created_at_utc, reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    return ordered


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = _newest_first(artifacts)
    reasons: dict[str, list[str]] = {}

    for granularity in GRANULARITIES:
        count = getattr(policy, granularity)
        bucket_key = _BUCKET_KEYS[granularity]
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            key = bucket_key(artifact.created_at_utc)
            if key not in seen:
                seen.add(key)
                reasons.setdefault(artifact.name, []).append(granularity)

    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append(LATEST)
    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append(PINNED)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if artifact.name in reasons),
        prune=tuple(artifact for artifact in ordered if artifact.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` is unsafe for ``artifacts``.

    A plan is safe when every artifact is classified exactly once and no
    pinned artifact, nor any of the ``keep_latest`` newest ones, is pruned.
    """
    ordered = _newest_first(artifacts)
    keep_names = {artifact.name for artifact in plan.keep}
    prune_names = {artifact.name for artifact in plan.prune}
    all_names = {artifact.name for artifact in ordered}

    if keep_names & prune_names:
        raise RetentionSafetyError(
            f"artifacts both kept and pruned: {sorted(keep_names & prune_names)}"
        )
    if keep_names | prune_names != all_names:
        raise RetentionSafetyError("plan does not classify exactly the given artifacts")

    protected = {artifact.name for artifact in ordered if artifact.pinned}
    protected.update(artifact.name for artifact in ordered[: policy.keep_latest])
    doomed = sorted(protected & prune_names)
    if doomed:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {doomed}")
