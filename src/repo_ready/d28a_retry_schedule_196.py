"""Deterministic capped exponential backoff schedules (variant d28a-196).

The schedule for a :class:`RetryPolicy` is a pure function of the policy: no
randomness is drawn and no clock is read. Instead of a sampled jitter value,
every step reports the inclusive ``[low, high]`` window a jittered delay may
fall in, so callers can check the worst-case wall-clock cost against a budget
before sleeping at all.

Delay for retry ``n`` (1-based) is ``min(max_delay, base_delay * multiplier ** (n - 1))``.
Its jitter window is ``delay * (1 - jitter)`` to ``min(max_delay, delay * (1 + jitter))``,
so ``max_delay`` stays a hard ceiling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "RetryPolicy",
    "RetrySchedule",
    "RetryScheduleError",
    "RetryStep",
    "compute_schedule",
    "policy_from_mapping",
]


class RetryScheduleError(ValueError):
    """Raised when a retry policy or policy record is invalid."""


def _require_number(name: str, value: Any, *, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    if number < minimum:
        raise RetryScheduleError(f"{name} must be >= {minimum:g}, got {value!r}")
    return number


@dataclass(frozen=True)
class RetryPolicy:
    """Validated backoff parameters; all durations are in seconds."""

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 2.0
    jitter: float = 0.0
    budget: float | None = None

    def __post_init__(self) -> None:
        base_delay = _require_number("base_delay", self.base_delay, minimum=0.0)
        max_delay = _require_number("max_delay", self.max_delay, minimum=0.0)
        if max_delay < base_delay:
            raise RetryScheduleError(f"max_delay ({self.max_delay!r}) must be >= base_delay ({self.base_delay!r})")
        multiplier = _require_number("multiplier", self.multiplier, minimum=1.0)
        jitter = _require_number("jitter", self.jitter, minimum=0.0)
        if jitter > 1.0:
            raise RetryScheduleError(f"jitter must be <= 1, got {self.jitter!r}")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise RetryScheduleError(f"max_attempts must be an int, got {type(self.max_attempts).__name__}")
        if self.max_attempts < 0:
            raise RetryScheduleError(f"max_attempts must be >= 0, got {self.max_attempts!r}")
        budget = None if self.budget is None else _require_number("budget", self.budget, minimum=0.0)

        object.__setattr__(self, "base_delay", base_delay)
        object.__setattr__(self, "max_delay", max_delay)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "jitter", jitter)
        object.__setattr__(self, "budget", budget)


@dataclass(frozen=True)
class RetryStep:
    """One retry: its nominal delay, jitter window and cumulative totals."""

    attempt: int
    delay: float
    low: float
    high: float
    cumulative: float
    cumulative_high: float


@dataclass(frozen=True)
class RetrySchedule:
    """Steps ordered by attempt, plus budget evaluation for the worst case."""

    policy: RetryPolicy
    steps: tuple[RetryStep, ...]

    @property
    def total_delay(self) -> float:
        return self.steps[-1].cumulative if self.steps else 0.0

    @property
    def worst_case_total(self) -> float:
        return self.steps[-1].cumulative_high if self.steps else 0.0

    @property
    def within_budget(self) -> bool:
        """True when even the worst-case jittered total fits the budget (or none is set)."""
        return self.policy.budget is None or self.worst_case_total <= self.policy.budget

    @property
    def first_over_budget(self) -> int | None:
        """Attempt number whose worst-case cumulative delay first exceeds the budget."""
        budget = self.policy.budget
        if budget is None:
            return None
        return next((step.attempt for step in self.steps if step.cumulative_high > budget), None)


def compute_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Return the deterministic backoff schedule for ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    steps: list[RetryStep] = []
    delay = policy.base_delay
    cumulative = 0.0
    cumulative_high = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        if attempt > 1:
            # Multiplying stays finite: once capped, min() pins the delay at max_delay.
            delay = min(policy.max_delay, delay * policy.multiplier)
        low = delay * (1.0 - policy.jitter)
        high = min(policy.max_delay, delay * (1.0 + policy.jitter))
        cumulative += delay
        cumulative_high += high
        steps.append(RetryStep(attempt, delay, low, high, cumulative, cumulative_high))
    return RetrySchedule(policy=policy, steps=tuple(steps))


_RECORD_FIELDS = frozenset({"base_delay", "max_delay", "max_attempts", "multiplier", "jitter", "budget"})
_REQUIRED_FIELDS = ("base_delay", "max_delay", "max_attempts")


def policy_from_mapping(record: Mapping[str, Any]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a config record, rejecting unknown or missing keys."""
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"policy record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _RECORD_FIELDS)
    if unknown:
        raise RetryScheduleError(f"unknown policy field(s): {', '.join(unknown)}")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise RetryScheduleError(f"missing policy field(s): {', '.join(missing)}")
    return RetryPolicy(**record)
