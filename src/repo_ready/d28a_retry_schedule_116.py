"""Deterministic capped exponential backoff schedules (variant d28a-116).

A :class:`RetryPolicy` describes a backoff: the delay before retry ``n``
(1-based) is ``base_delay * multiplier ** (n - 1)``, capped at ``max_delay``.
Jitter is not sampled; instead each attempt reports the closed interval
``[delay * (1 - jitter), min(delay * (1 + jitter), max_delay)]`` a randomized
client could wait, so schedules are fully reproducible.  Cumulative bounds
are tracked per attempt and checked against an optional total wall-clock
``budget`` (seconds).

All values are seconds, rounded to microseconds.  The module is pure: it has
no side effects and depends only on the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

MAX_ATTEMPTS_LIMIT = 10_000

_PRECISION = 6
_REQUIRED_FIELDS = frozenset({"base_delay", "max_delay", "max_attempts"})
_OPTIONAL_FIELDS = frozenset({"multiplier", "jitter", "budget"})


class RetryScheduleError(ValueError):
    """Raised when a retry policy or record is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Validated parameters of a capped exponential backoff."""

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 2.0
    jitter: float = 0.0
    budget: float | None = None

    def __post_init__(self) -> None:
        base_delay = _number("base_delay", self.base_delay)
        max_delay = _number("max_delay", self.max_delay)
        multiplier = _number("multiplier", self.multiplier)
        jitter = _number("jitter", self.jitter)
        if base_delay < 0:
            raise RetryScheduleError("base_delay must be >= 0")
        if max_delay < base_delay:
            raise RetryScheduleError("max_delay must be >= base_delay")
        if multiplier < 1:
            raise RetryScheduleError("multiplier must be >= 1")
        if not 0 <= jitter <= 1:
            raise RetryScheduleError("jitter must be between 0 and 1")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise RetryScheduleError("max_attempts must be an integer")
        if not 0 <= self.max_attempts <= MAX_ATTEMPTS_LIMIT:
            raise RetryScheduleError(f"max_attempts must be between 0 and {MAX_ATTEMPTS_LIMIT}")
        if self.budget is not None and _number("budget", self.budget) < 0:
            raise RetryScheduleError("budget must be >= 0")


@dataclass(frozen=True)
class RetryAttempt:
    """One retry: its nominal delay, jitter bounds and cumulative bounds."""

    attempt: int
    delay: float
    min_delay: float
    max_delay: float
    cumulative_min: float
    cumulative_max: float


@dataclass(frozen=True)
class RetrySchedule:
    """The ordered attempts of a policy and their budget check."""

    policy: RetryPolicy
    attempts: tuple[RetryAttempt, ...]

    @property
    def total_min(self) -> float:
        """Best-case total wait across all attempts."""
        return self.attempts[-1].cumulative_min if self.attempts else 0.0

    @property
    def total_max(self) -> float:
        """Worst-case total wait across all attempts."""
        return self.attempts[-1].cumulative_max if self.attempts else 0.0

    @property
    def within_budget(self) -> bool:
        """True when the worst-case total fits the policy budget (or none is set)."""
        return self.policy.budget is None or self.total_max <= self.policy.budget

    def attempts_within_budget(self) -> tuple[RetryAttempt, ...]:
        """Return the leading attempts whose worst-case cumulative wait fits the budget."""
        budget = self.policy.budget
        if budget is None:
            return self.attempts
        return tuple(a for a in self.attempts if a.cumulative_max <= budget)


def compute_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Return the deterministic backoff schedule for ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    attempts: list[RetryAttempt] = []
    nominal = float(policy.base_delay)
    cumulative_min = cumulative_max = 0.0
    for number in range(1, policy.max_attempts + 1):
        delay = min(nominal, policy.max_delay)
        low = _round(delay * (1 - policy.jitter))
        high = _round(min(delay * (1 + policy.jitter), policy.max_delay))
        cumulative_min = _round(cumulative_min + low)
        cumulative_max = _round(cumulative_max + high)
        attempts.append(RetryAttempt(number, _round(delay), low, high, cumulative_min, cumulative_max))
        if nominal < policy.max_delay:
            nominal *= policy.multiplier
    return RetrySchedule(policy, tuple(attempts))


def policy_from_mapping(record: Mapping[str, object]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a mapping such as parsed JSON config.

    Unknown or missing keys raise :class:`RetryScheduleError`; field values
    are validated by :class:`RetryPolicy`.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError("retry policy record must be a mapping")
    keys = set(record)
    if not all(isinstance(key, str) for key in keys):
        raise RetryScheduleError("retry policy record keys must be strings")
    missing = sorted(_REQUIRED_FIELDS - keys)
    if missing:
        raise RetryScheduleError(f"retry policy record is missing: {', '.join(missing)}")
    unknown = sorted(keys - _REQUIRED_FIELDS - _OPTIONAL_FIELDS)
    if unknown:
        raise RetryScheduleError(f"retry policy record has unknown keys: {', '.join(unknown)}")
    return RetryPolicy(**record)  # type: ignore[arg-type]


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number")
    if not math.isfinite(value):
        raise RetryScheduleError(f"{name} must be finite")
    return float(value)


def _round(value: float) -> float:
    return round(value, _PRECISION)
