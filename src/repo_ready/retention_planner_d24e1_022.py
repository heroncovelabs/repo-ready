"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

:func:`plan_retention` splits artifacts into a keep set and a prune set.  It
only plans: nothing is read from or deleted on disk.

An artifact is kept when at least one of these rules applies:

* ``pinned``: its ``pinned`` flag is set or its id is listed in ``pinned_ids``;
* ``latest``: it is among the ``keep_latest`` newest artifacts (safety floor);
* ``hourly``, ``daily``, ``weekly``, ``monthly``: it is the newest artifact in
  one of the N most recent *non-empty* buckets of that tier, N being the
  policy count for the tier.

Buckets are UTC calendar hours, days, ISO 8601 weeks (starting Monday) and
months.  Only buckets that hold an artifact use up a count, so the plan never
depends on the current time and a paused pipeline does not age out its history.
The rules are independent: one artifact may satisfy several tiers, and pinned
artifacts take part in bucketing like any other.

Artifacts with identical timestamps are ranked by id, the lowest id counting as
newest, so the plan never depends on input order.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionDecision",
    "RetentionPlan",
    "RetentionPolicy",
    "parse_artifact",
    "plan_retention",
    "verify_retention_plan",
]

_ARTIFACT_KEYS = frozenset({"id", "created_at", "size_bytes", "pinned"})

# Tier name (also the policy attribute) and the bucket of a UTC timestamp.
_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.date(), ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _require_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must not be negative")


@dataclass(frozen=True)
class Artifact:
    """A validated build artifact; ``created_at`` is normalized to UTC."""

    id: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.id, str):
            raise TypeError("artifact id must be a string")
        if not self.id:
            raise ValueError("artifact id must not be empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"artifact {self.id!r}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.id!r}: created_at must be timezone-aware")
        _require_count(f"artifact {self.id!r}: size_bytes", self.size_bytes)
        if not isinstance(self.pinned, bool):
            raise TypeError(f"artifact {self.id!r}: pinned must be a boolean")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per tier and the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            _require_count(name, getattr(self, name))


@dataclass(frozen=True)
class RetentionDecision:
    """One artifact and the rules keeping it; no reasons means it is pruned."""

    artifact: Artifact
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.artifact.id,
            "size_bytes": self.artifact.size_bytes,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class RetentionPlan:
    """Kept and pruned artifacts, each ordered newest first."""

    keep: tuple[RetentionDecision, ...]
    prune: tuple[RetentionDecision, ...]

    @property
    def keep_ids(self) -> tuple[str, ...]:
        return tuple(decision.artifact.id for decision in self.keep)

    @property
    def prune_ids(self) -> tuple[str, ...]:
        return tuple(decision.artifact.id for decision in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(decision.artifact.size_bytes for decision in self.keep)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(decision.artifact.size_bytes for decision in self.prune)

    def to_dict(self) -> dict[str, object]:
        return {
            "keep": [decision.to_dict() for decision in self.keep],
            "prune": [decision.to_dict() for decision in self.prune],
            "kept_bytes": self.kept_bytes,
            "reclaimed_bytes": self.reclaimed_bytes,
        }


def parse_artifact(raw: Mapping[str, object]) -> Artifact:
    """Validate one artifact mapping (for example parsed from JSON).

    Keys are ``id``, ``created_at`` (an aware datetime or an ISO 8601 string
    with an offset or ``Z``), ``size_bytes`` and the optional ``pinned``.
    Unknown keys are rejected so that a misspelt ``pinned`` cannot silently
    drop protection.  Raises ``TypeError`` or ``ValueError``.
    """
    if not isinstance(raw, Mapping):
        raise TypeError("artifacts must be mappings or Artifact instances")
    unknown = sorted(repr(key) for key in raw if key not in _ARTIFACT_KEYS)
    if unknown:
        raise ValueError(f"unknown artifact keys: {', '.join(unknown)}")
    created_at = raw.get("created_at")
    if isinstance(created_at, str):
        created_at = datetime.fromisoformat(created_at)
    return Artifact(
        raw.get("id"),  # type: ignore[arg-type]
        created_at,  # type: ignore[arg-type]
        raw.get("size_bytes"),  # type: ignore[arg-type]
        raw.get("pinned", False),  # type: ignore[arg-type]
    )


def plan_retention(
    artifacts: Iterable[Mapping[str, object] | Artifact],
    policy: RetentionPolicy,
    *,
    pinned_ids: Iterable[str] = (),
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    ``pinned_ids`` pins artifacts in addition to their own ``pinned`` flag.
    Raises ``TypeError`` for wrongly typed input and ``ValueError`` for invalid
    values, duplicate artifact ids, or pinned ids that match no artifact (a
    likely typo that would otherwise leave the intended artifact unprotected).
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    if isinstance(artifacts, (str, bytes, Mapping)):
        raise TypeError("artifacts must be an iterable of artifacts")
    if isinstance(pinned_ids, (str, bytes)):
        raise TypeError("pinned_ids must be an iterable of ids, not a single string")

    by_id: dict[str, Artifact] = {}
    for raw in artifacts:
        artifact = raw if isinstance(raw, Artifact) else parse_artifact(raw)
        if artifact.id in by_id:
            raise ValueError(f"duplicate artifact id: {artifact.id!r}")
        by_id[artifact.id] = artifact

    pins = frozenset(pinned_ids)
    unknown = sorted(repr(pin) for pin in pins if pin not in by_id)
    if unknown:
        raise ValueError(f"pinned ids match no artifact: {', '.join(unknown)}")

    ordered = _newest_first(by_id.values())
    reasons: dict[str, list[str]] = {artifact.id: [] for artifact in ordered}
    for position, artifact in enumerate(ordered):
        if artifact.pinned or artifact.id in pins:
            reasons[artifact.id].append("pinned")
        if position < policy.keep_latest:
            reasons[artifact.id].append("latest")
    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.id].append(tier)

    decisions = [RetentionDecision(a, tuple(reasons[a.id])) for a in ordered]
    plan = RetentionPlan(
        keep=tuple(d for d in decisions if d.reasons),
        prune=tuple(d for d in decisions if not d.reasons),
    )
    verify_retention_plan(plan, ordered, policy, pinned_ids=pins)
    return plan


def verify_retention_plan(
    plan: RetentionPlan,
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy,
    *,
    pinned_ids: Iterable[str] = (),
) -> None:
    """Check that ``plan`` is safe to execute against ``artifacts``.

    Use this before deleting anything if the plan may be stale or was built
    elsewhere.  It raises ``ValueError`` unless every artifact appears exactly
    once, unchanged, and no pruned artifact is pinned, inside the latest-N
    floor, or marked with a reason to keep it.  Tier selection is not
    recomputed.
    """
    current = _newest_first(artifacts)
    planned = [d.artifact for d in (*plan.keep, *plan.prune)]
    if _newest_first(planned) != current or len({a.id for a in current}) != len(current):
        raise ValueError("plan does not cover each artifact exactly once")

    pins = set(pinned_ids) | {a.id for a in current if a.pinned}
    protected = pins | {a.id for a in current[: policy.keep_latest]}
    unsafe = sorted(
        d.artifact.id for d in plan.prune if d.reasons or d.artifact.id in protected
    )
    if unsafe:
        raise ValueError(f"plan prunes protected artifacts: {', '.join(unsafe)}")


def _newest_first(artifacts: Iterable[Artifact]) -> list[Artifact]:
    # Stable sorts: id ascending breaks ties between equal timestamps.
    by_id = sorted(artifacts, key=lambda a: a.id)
    return sorted(by_id, key=lambda a: a.created_at, reverse=True)
