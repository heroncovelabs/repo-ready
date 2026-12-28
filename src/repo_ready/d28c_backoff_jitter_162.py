"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant d28c-162. Each delay is drawn from ``uniform(base_delay, previous * multiplier)``
(the "decorrelated jitter" scheme), clamped to ``max_delay``. An optional
``total_timeout`` caps the cumulative delay: the final step is truncated to the
remaining budget and the schedule stops there. A fixed ``seed`` makes every
schedule reproducible. Stdlib only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BackoffConfigError",
    "BackoffPolicy",
    "BackoffStep",
    "compute_schedule",
    "parse_policy",
]

_REQUIRED_FIELDS = ("base_delay", "max_delay", "max_attempts")
_OPTIONAL_FIELDS = ("multiplier", "total_timeout", "seed")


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
    """Validated backoff parameters; delays are in seconds."""

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 3.0
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base_delay = _require_number("base_delay", self.base_delay)
        max_delay = _require_number("max_delay", self.max_delay)
        multiplier = _require_number("multiplier", self.multiplier)
        max_attempts = _require_int("max_attempts", self.max_attempts)
        _require_int("seed", self.seed)
        if base_delay <= 0:
            raise BackoffConfigError("base_delay must be positive")
        if max_delay < base_delay:
            raise BackoffConfigError("max_delay must be >= base_delay")
        if multiplier < 1:
            raise BackoffConfigError("multiplier must be >= 1")
        if max_attempts < 0:
            raise BackoffConfigError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            total_timeout = _require_number("total_timeout", self.total_timeout)
            if total_timeout < 0:
                raise BackoffConfigError("total_timeout must be >= 0")
            object.__setattr__(self, "total_timeout", total_timeout)
        object.__setattr__(self, "base_delay", base_delay)
        object.__setattr__(self, "max_delay", max_delay)
        object.__setattr__(self, "multiplier", multiplier)


@dataclass(frozen=True)
class BackoffStep:
    """One retry wait: 1-based ``attempt``, its ``delay`` and cumulative ``elapsed``."""

    attempt: int
    delay: float
    elapsed: float


def parse_policy(record: Mapping[str, object]) -> BackoffPolicy:
    """Build a policy from a mapping, rejecting missing, unknown or mistyped fields."""
    if not isinstance(record, Mapping):
        raise BackoffConfigError("policy record must be a mapping")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise BackoffConfigError(f"missing field(s): {', '.join(missing)}")
    unknown = sorted(str(key) for key in record if key not in _REQUIRED_FIELDS + _OPTIONAL_FIELDS)
    if unknown:
        raise BackoffConfigError(f"unknown field(s): {', '.join(unknown)}")
    return BackoffPolicy(**record)  # type: ignore[arg-type]


def compute_schedule(policy: BackoffPolicy) -> tuple[BackoffStep, ...]:
    """Return the retry delays for ``policy`` in attempt order.

    The result is identical for identical policies. It is empty when
    ``max_attempts`` is 0 or ``total_timeout`` is 0.
    """
    if not isinstance(policy, BackoffPolicy):
        raise BackoffConfigError("policy must be a BackoffPolicy")
    rng = random.Random(policy.seed)
    steps: list[BackoffStep] = []
    previous = policy.base_delay
    elapsed = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        upper = max(policy.base_delay, previous * policy.multiplier)
        delay = min(policy.max_delay, rng.uniform(policy.base_delay, upper))
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if delay >= remaining:
                if remaining > 0:
                    steps.append(
                        BackoffStep(attempt=attempt, delay=remaining, elapsed=policy.total_timeout)
                    )
                break
        elapsed += delay
        steps.append(BackoffStep(attempt=attempt, delay=delay, elapsed=elapsed))
        previous = delay
    return tuple(steps)
