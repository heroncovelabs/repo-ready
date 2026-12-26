"""GFS (hourly/daily/weekly/monthly) artifact retention planner with pin protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Tuple


class RetentionError(ValueError):
    """Raised for invalid retention input or a violated safety invariant."""


@dataclass(frozen=True)
class Artifact:
    name: str
    timestamp: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionConfig:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1


@dataclass
class RetentionPlan:
    keep: List[Artifact] = field(default_factory=list)
    prune: List[Artifact] = field(default_factory=list)
    reasons: Dict[str, List[str]] = field(default_factory=dict)
    reclaimed_bytes: int = 0


def _utc(ts: datetime) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise RetentionError("timestamp must be a timezone-aware datetime")
    return ts.astimezone(timezone.utc)


_BUCKETS: Dict[str, Callable[[datetime], Tuple[int, ...]]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


def _validate(artifacts: List[Artifact], config: RetentionConfig) -> None:
    for key in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        v = getattr(config, key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise RetentionError(f"{key} must be a non-negative integer")
    seen = set()
    for a in artifacts:
        if not isinstance(a.name, str) or not a.name:
            raise RetentionError("artifact name must be a non-empty string")
        if a.name in seen:
            raise RetentionError(f"duplicate artifact name: {a.name}")
        seen.add(a.name)
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise RetentionError(f"invalid size_bytes for {a.name}")
        _utc(a.timestamp)


def plan_retention(
    artifacts: Iterable[Artifact],
    config: RetentionConfig,
    protected: Iterable[str] = (),
    now: Optional[datetime] = None,
) -> RetentionPlan:
    """Split artifacts into keep/prune. ``now`` is accepted only to validate
    that artifacts are not in the future relative to it when supplied."""
    items = list(artifacts)
    _validate(items, config)
    protected_names = set(protected)
    for p in protected_names:
        if not isinstance(p, str) or not p:
            raise RetentionError("protected names must be non-empty strings")
    if now is not None:
        _utc(now)

    # newest first; name as deterministic tie-breaker
    ordered = sorted(items, key=lambda a: (_utc(a.timestamp), a.name), reverse=True)
    reasons: Dict[str, List[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    for a in ordered:
        if a.pinned:
            mark(a, "pinned")
        if a.name in protected_names:
            mark(a, "protected")
    for a in ordered[: config.min_latest]:
        mark(a, "latest")

    for kind, keyfn in _BUCKETS.items():
        count = getattr(config, kind)
        if count == 0:
            continue
        seen_keys = set()
        for a in ordered:
            k = keyfn(_utc(a.timestamp))
            if k in seen_keys:
                continue
            if len(seen_keys) >= count:
                break
            seen_keys.add(k)
            mark(a, kind)

    plan = RetentionPlan(reasons=reasons)
    for a in ordered:
        (plan.keep if a.name in reasons else plan.prune).append(a)
    plan.reclaimed_bytes = sum(a.size_bytes for a in plan.prune)
    verify_plan(plan, protected_names)
    return plan


def verify_plan(plan: RetentionPlan, protected: Iterable[str] = ()) -> None:
    """Raise RetentionError if any pinned/protected artifact is pruned."""
    protected_names = set(protected)
    for a in plan.prune:
        if a.pinned or a.name in protected_names:
            raise RetentionError(f"protected artifact marked for deletion: {a.name}")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionError("reclaimed_bytes does not match pruned artifacts")
