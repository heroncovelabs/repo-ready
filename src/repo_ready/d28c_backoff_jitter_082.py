"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_schedule`` turns a validated ``BackoffPolicy`` into the ordered retry
delays (in seconds) a client should sleep between attempts.  Each delay uses
"decorrelated jitter": it is drawn uniformly from ``[base_delay, previous *
multiplier]`` and then clamped to ``max_delay``.  Randomness comes from a
private ``random.Random(seed)``, so the same policy always yields the same
schedule and never touches the global random state.

When ``total_timeout`` is set, the cumulative sleep never exceeds it: the delay
that would cross the budget is shortened to the remaining time and the
schedule stops there.  ``policy_from_mapping`` builds a policy from an
untrusted record (e.g. parsed JSON), rejecting unknown keys and wrong types.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields


class BackoffConfigError(ValueError):
    """Raised when a backoff policy or policy record is invalid."""


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffConfigError(f"{name} must be a number")
    if not math.isfinite(value):
        raise BackoffConfigError(f"{name} must be finite")
    return float(value)


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffConfigError(f"{name} must be an integer")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters for a bounded, seeded decorrelated-jitter backoff schedule."""

    base_delay: float = 0.1
    max_delay: float = 30.0
    multiplier: float = 3.0
    max_attempts: int = 5
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _require_number("base_delay", self.base_delay)
        cap = _require_number("max_delay", self.max_delay)
        multiplier = _require_number("multiplier", self.multiplier)
        attempts = _require_int("max_attempts", self.max_attempts)
        _require_int("seed", self.seed)
        if base <= 0:
            raise BackoffConfigError("base_delay must be positive")
        if cap < base:
            raise BackoffConfigError("max_delay must be >= base_delay")
        if multiplier < 1:
            raise BackoffConfigError("multiplier must be >= 1")
        if attempts < 0:
            raise BackoffConfigError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            if _require_number("total_timeout", self.total_timeout) < 0:
                raise BackoffConfigError("total_timeout must be >= 0")


@dataclass(frozen=True)
class BackoffSchedule:
    """Ordered retry delays and whether ``total_timeout`` cut them short."""

    delays: tuple[float, ...]
    truncated: bool

    @property
    def total(self) -> float:
        return math.fsum(self.delays)


_POLICY_FIELDS = tuple(f.name for f in fields(BackoffPolicy))


def policy_from_mapping(record: Mapping[str, object]) -> BackoffPolicy:
    """Build a policy from a record; missing keys use the defaults."""
    if not isinstance(record, Mapping):
        raise BackoffConfigError("policy record must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _POLICY_FIELDS)
    if unknown:
        raise BackoffConfigError(f"unknown policy keys: {', '.join(unknown)}")
    return BackoffPolicy(**record)  # type: ignore[arg-type]


def compute_schedule(policy: BackoffPolicy) -> BackoffSchedule:
    """Return the deterministic delay schedule for ``policy``."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffConfigError("policy must be a BackoffPolicy")
    rng = random.Random(policy.seed)
    delays: list[float] = []
    elapsed = 0.0
    previous = float(policy.base_delay)
    for _ in range(policy.max_attempts):
        upper = previous * policy.multiplier
        delay = min(float(policy.max_delay), rng.uniform(policy.base_delay, upper))
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if delay > remaining:
                if remaining > 0:
                    delays.append(float(remaining))
                return BackoffSchedule(tuple(delays), truncated=True)
        delays.append(delay)
        elapsed += delay
        previous = delay
    return BackoffSchedule(tuple(delays), truncated=False)
