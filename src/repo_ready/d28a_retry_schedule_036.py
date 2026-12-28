"""Deterministic capped exponential backoff schedules (variant d28a-036).

A :class:`RetryPolicy` describes how long to wait before each retry: the
nominal delay before retry ``n`` (1-based) is
``base_delay_s * multiplier ** (n - 1)``, capped at ``max_delay_s``.  Jitter
is never sampled; instead each step reports the closed interval
``[delay * (1 - jitter_ratio), delay * (1 + jitter_ratio)]`` that a jittered
delay may fall in, with the upper bound also clipped to ``max_delay_s`` so
the cap is a hard limit.

:func:`build_schedule` turns a policy into a :class:`RetrySchedule` whose
steps are ordered by attempt number and carry cumulative wall-clock bounds,
so callers can check a total budget without any clock or randomness.
:func:`parse_policy` validates an untrusted mapping (for example decoded
JSON) into a policy.  The module is pure: no I/O, no global state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

MAX_ATTEMPTS_LIMIT = 10_000

_REQUIRED_FIELDS = ("base_delay_s", "max_delay_s", "max_attempts")
_OPTIONAL_FIELDS = ("multiplier", "jitter_ratio", "budget_s")


class RetryScheduleError(ValueError):
    """Raised when a retry policy or record is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Validated parameters for a capped exponential backoff."""

    base_delay_s: float
    max_delay_s: float
    max_attempts: int
    multiplier: float = 2.0
    jitter_ratio: float = 0.0
    budget_s: float | None = None

    def __post_init__(self) -> None:
        base = _non_negative_number("base_delay_s", self.base_delay_s)
        cap = _non_negative_number("max_delay_s", self.max_delay_s)
        if cap < base:
            raise RetryScheduleError("max_delay_s must be greater than or equal to base_delay_s")
        multiplier = _non_negative_number("multiplier", self.multiplier)
        if multiplier < 1:
            raise RetryScheduleError("multiplier must be at least 1")
        jitter = _non_negative_number("jitter_ratio", self.jitter_ratio)
        if jitter > 1:
            raise RetryScheduleError("jitter_ratio must be between 0 and 1")
        attempts = self.max_attempts
        if isinstance(attempts, bool) or not isinstance(attempts, int):
            raise RetryScheduleError("max_attempts must be an integer")
        if not 0 <= attempts <= MAX_ATTEMPTS_LIMIT:
            raise RetryScheduleError(f"max_attempts must be between 0 and {MAX_ATTEMPTS_LIMIT}")
        budget = self.budget_s
        if budget is not None:
            budget = _non_negative_number("budget_s", budget)
        object.__setattr__(self, "base_delay_s", base)
        object.__setattr__(self, "max_delay_s", cap)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "jitter_ratio", jitter)
        object.__setattr__(self, "budget_s", budget)


@dataclass(frozen=True)
class RetryStep:
    """One retry: its nominal delay, jitter bounds and cumulative bounds."""

    attempt: int
    delay_s: float
    min_delay_s: float
    max_delay_s: float
    cumulative_min_s: float
    cumulative_max_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """Ordered retry steps plus total wall-clock bounds and budget verdict."""

    steps: tuple[RetryStep, ...]
    total_min_s: float
    total_max_s: float
    budget_s: float | None

    @property
    def within_budget(self) -> bool:
        """True when even the worst-case total wait fits the budget (or no budget)."""
        return self.budget_s is None or self.total_max_s <= self.budget_s

    @property
    def attempts_within_budget(self) -> int:
        """Number of leading retries whose worst-case cumulative wait fits the budget."""
        if self.budget_s is None:
            return len(self.steps)
        return sum(1 for step in self.steps if step.cumulative_max_s <= self.budget_s)


def build_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Return the deterministic backoff schedule for ``policy``.

    Steps are ordered by ``attempt`` (starting at 1).  A policy with
    ``max_attempts == 0`` yields an empty schedule with zero totals.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError("policy must be a RetryPolicy")
    steps: list[RetryStep] = []
    delay = policy.base_delay_s
    total_min = 0.0
    total_max = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        low = delay * (1 - policy.jitter_ratio)
        high = min(delay * (1 + policy.jitter_ratio), policy.max_delay_s)
        total_min += low
        total_max += high
        steps.append(RetryStep(attempt, delay, low, high, total_min, total_max))
        # Multiplying an already capped delay cannot overflow: min() clamps it.
        delay = min(delay * policy.multiplier, policy.max_delay_s)
    return RetrySchedule(tuple(steps), total_min, total_max, policy.budget_s)


def parse_policy(record: Mapping[str, Any]) -> RetryPolicy:
    """Validate ``record`` and return the :class:`RetryPolicy` it describes.

    ``base_delay_s``, ``max_delay_s`` and ``max_attempts`` are required;
    ``multiplier``, ``jitter_ratio`` and ``budget_s`` are optional.  Unknown
    keys are rejected so typos do not silently fall back to defaults.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError("retry policy record must be a mapping")
    if not record:
        raise RetryScheduleError("retry policy record is empty")
    unknown = sorted(str(key) for key in record if key not in _REQUIRED_FIELDS + _OPTIONAL_FIELDS)
    if unknown:
        raise RetryScheduleError(f"unknown retry policy field(s): {', '.join(unknown)}")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise RetryScheduleError(f"missing retry policy field(s): {', '.join(missing)}")
    return RetryPolicy(**{str(key): value for key, value in record.items()})


def _non_negative_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise RetryScheduleError(f"{name} must be finite")
    if number < 0:
        raise RetryScheduleError(f"{name} must not be negative")
    return number
