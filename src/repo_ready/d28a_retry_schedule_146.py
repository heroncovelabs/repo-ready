"""Deterministic capped exponential backoff schedules (variant d28a-146).

``compute_retry_schedule`` expands a ``RetryPolicy`` into one ``RetryAttempt``
per retry.  The nominal delay of retry ``n`` (1-based) is
``min(base_delay * multiplier ** (n - 1), max_delay)``.  No randomness is
used: jitter is reported as an inclusive ``[low, high]`` window around the
nominal delay, with ``high`` never exceeding ``max_delay``.

When ``budget`` is set, retries are kept only while the worst-case cumulative
wait (the sum of every ``high`` bound so far) fits within it; later retries
are dropped and the schedule is marked ``truncated``.

``policy_from_mapping`` builds a policy from a loosely typed record such as
parsed JSON, rejecting unknown or malformed fields.  Every validation failure
raises ``RetryScheduleError`` with a message naming the offending field.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

MAX_ATTEMPTS_LIMIT = 1000

_FIELDS = ("base_delay", "multiplier", "max_delay", "max_attempts", "jitter", "budget")
_REQUIRED = ("base_delay", "max_attempts")


class RetryScheduleError(ValueError):
    """Raised when a retry policy or policy record is invalid."""


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise RetryScheduleError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class RetryPolicy:
    """Parameters of a capped exponential backoff, validated on construction.

    ``max_delay`` defaults to unlimited (``None``); ``jitter`` is a fraction in
    ``[0, 1]`` of the nominal delay; ``budget`` is the total number of seconds
    all retries may wait, or ``None`` for no limit.
    """

    base_delay: float
    max_attempts: int
    multiplier: float = 2.0
    max_delay: float | None = None
    jitter: float = 0.0
    budget: float | None = None

    def __post_init__(self) -> None:
        if _check_number("base_delay", self.base_delay) < 0:
            raise RetryScheduleError("base_delay must be >= 0")
        if _check_number("multiplier", self.multiplier) < 1:
            raise RetryScheduleError("multiplier must be >= 1")
        if self.max_delay is not None:
            if _check_number("max_delay", self.max_delay) < self.base_delay:
                raise RetryScheduleError("max_delay must be >= base_delay")
        jitter = _check_number("jitter", self.jitter)
        if not 0 <= jitter <= 1:
            raise RetryScheduleError("jitter must be between 0 and 1")
        if self.budget is not None and _check_number("budget", self.budget) < 0:
            raise RetryScheduleError("budget must be >= 0")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise RetryScheduleError(
                f"max_attempts must be an integer, got {type(self.max_attempts).__name__}"
            )
        if not 0 <= self.max_attempts <= MAX_ATTEMPTS_LIMIT:
            raise RetryScheduleError(f"max_attempts must be between 0 and {MAX_ATTEMPTS_LIMIT}")


@dataclass(frozen=True)
class RetryAttempt:
    """One retry: its 1-based number, nominal delay, and jitter window."""

    attempt: int
    delay: float
    low: float
    high: float
    cumulative_high: float


@dataclass(frozen=True)
class RetrySchedule:
    """Retries in attempt order, plus totals and the budget outcome."""

    attempts: tuple[RetryAttempt, ...]
    truncated: bool

    @property
    def total_low(self) -> float:
        """Best-case total wait across every scheduled retry."""
        return math.fsum(a.low for a in self.attempts)

    @property
    def total_high(self) -> float:
        """Worst-case total wait across every scheduled retry."""
        return self.attempts[-1].cumulative_high if self.attempts else 0.0


def compute_retry_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Expand ``policy`` into a deterministic, budget-checked schedule."""
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    cap = math.inf if policy.max_delay is None else float(policy.max_delay)
    attempts: list[RetryAttempt] = []
    delay = min(float(policy.base_delay), cap)
    cumulative = 0.0
    for number in range(1, policy.max_attempts + 1):
        low = delay * (1 - policy.jitter)
        high = min(delay * (1 + policy.jitter), cap)
        if policy.budget is not None and cumulative + high > policy.budget:
            return RetrySchedule(tuple(attempts), truncated=True)
        cumulative += high
        attempts.append(RetryAttempt(number, delay, low, high, cumulative))
        delay = min(delay * policy.multiplier, cap)
    return RetrySchedule(tuple(attempts), truncated=False)


def policy_from_mapping(record: Mapping[str, object]) -> RetryPolicy:
    """Build a ``RetryPolicy`` from a record, rejecting unknown or missing fields."""
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _FIELDS)
    if unknown:
        raise RetryScheduleError(f"unknown field(s): {', '.join(unknown)}")
    missing = [name for name in _REQUIRED if name not in record]
    if missing:
        raise RetryScheduleError(f"missing required field(s): {', '.join(missing)}")
    return RetryPolicy(**record)  # type: ignore[arg-type]
