"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_schedule`` turns a ``BackoffPolicy`` and an integer seed into a
``BackoffSchedule`` of retry delays (variant d28c-142).  Each delay follows the
decorrelated-jitter recurrence::

    delay[n] = min(max_delay, uniform(base_delay, delay[n - 1] * multiplier))

with ``delay[-1] = base_delay``, drawn from a private ``random.Random(seed)``
so the same policy and seed always yield the same schedule.  When
``total_timeout`` is set, the final delay is clipped so the cumulative wait
never exceeds it, and the schedule stops once the budget is spent.

``policy_from_mapping`` builds a policy from a loosely typed record (for
example parsed JSON), rejecting unknown keys and wrongly typed values.
Invalid input raises ``BackoffConfigError``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BackoffConfigError",
    "BackoffPolicy",
    "BackoffSchedule",
    "BackoffStep",
    "compute_schedule",
    "policy_from_mapping",
]


class BackoffConfigError(ValueError):
    """Raised when a backoff policy, record, or seed is invalid."""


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
    """Validated backoff parameters; delays and timeouts are in seconds.

    ``max_attempts`` is the number of retry delays to produce (``0`` yields an
    empty schedule).  ``total_timeout`` of ``None`` means no overall cap.
    """

    base_delay: float
    max_delay: float
    multiplier: float = 3.0
    max_attempts: int = 5
    total_timeout: float | None = None

    def __post_init__(self) -> None:
        base = _require_number("base_delay", self.base_delay)
        cap = _require_number("max_delay", self.max_delay)
        multiplier = _require_number("multiplier", self.multiplier)
        attempts = _require_int("max_attempts", self.max_attempts)
        if base <= 0:
            raise BackoffConfigError("base_delay must be positive")
        if cap < base:
            raise BackoffConfigError("max_delay must be >= base_delay")
        if multiplier < 1:
            raise BackoffConfigError("multiplier must be >= 1")
        if attempts < 0:
            raise BackoffConfigError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            timeout = _require_number("total_timeout", self.total_timeout)
            if timeout < 0:
                raise BackoffConfigError("total_timeout must be >= 0")
            object.__setattr__(self, "total_timeout", timeout)
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "multiplier", multiplier)


@dataclass(frozen=True)
class BackoffStep:
    """One retry: 1-based ``attempt``, its ``delay``, and cumulative ``elapsed``."""

    attempt: int
    delay: float
    elapsed: float


@dataclass(frozen=True)
class BackoffSchedule:
    """Ordered retry steps; ``truncated`` is true when ``total_timeout`` cut it short."""

    steps: tuple[BackoffStep, ...]
    truncated: bool

    @property
    def delays(self) -> tuple[float, ...]:
        return tuple(step.delay for step in self.steps)

    @property
    def total_delay(self) -> float:
        return self.steps[-1].elapsed if self.steps else 0.0


def compute_schedule(policy: BackoffPolicy, seed: int) -> BackoffSchedule:
    """Return the deterministic retry schedule for ``policy`` and ``seed``."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffConfigError("policy must be a BackoffPolicy")
    seed = _require_int("seed", seed)
    rng = random.Random(seed)
    steps: list[BackoffStep] = []
    previous = policy.base_delay
    elapsed = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        delay = min(policy.max_delay, rng.uniform(policy.base_delay, previous * policy.multiplier))
        previous = delay
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if remaining <= 0:
                return BackoffSchedule(tuple(steps), truncated=True)
            if delay >= remaining:
                steps.append(BackoffStep(attempt, remaining, policy.total_timeout))
                return BackoffSchedule(tuple(steps), truncated=attempt < policy.max_attempts)
        elapsed += delay
        steps.append(BackoffStep(attempt, delay, elapsed))
    return BackoffSchedule(tuple(steps), truncated=False)


_POLICY_FIELDS = ("base_delay", "max_delay", "multiplier", "max_attempts", "total_timeout")
_REQUIRED_FIELDS = ("base_delay", "max_delay")


def policy_from_mapping(record: Mapping[str, object]) -> BackoffPolicy:
    """Build a ``BackoffPolicy`` from a record such as a parsed JSON object."""
    if not isinstance(record, Mapping):
        raise BackoffConfigError("record must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _POLICY_FIELDS)
    if unknown:
        raise BackoffConfigError(f"unknown policy fields: {', '.join(unknown)}")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise BackoffConfigError(f"missing policy fields: {', '.join(missing)}")
    return BackoffPolicy(**record)  # type: ignore[arg-type]
