"""Deterministic capped exponential backoff schedules (variant d28a-176).

A :class:`RetryPolicy` describes how long to wait before each retry: the
first retry waits ``base_delay_s``, every following retry multiplies the
previous delay by ``multiplier``, and no delay ever exceeds ``max_delay_s``.
Jitter is not sampled; instead each attempt reports the closed interval
``[delay * (1 - jitter_ratio), delay * (1 + jitter_ratio)]`` that a jittered
delay may fall into, with the upper bound also clamped to ``max_delay_s``.

:func:`compute_schedule` turns a policy into a :class:`RetrySchedule` listing
attempts in ascending order together with best- and worst-case cumulative
wait times, and checks the worst case against an optional wall-clock budget.
:func:`policy_from_mapping` builds a policy from an untrusted record such as
parsed JSON, rejecting unknown, missing or mistyped fields.

The module is pure: no randomness, clocks, I/O or global state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

MAX_ATTEMPTS_LIMIT = 10_000

_REQUIRED_FIELDS = ("base_delay_s", "max_delay_s", "max_attempts")
_OPTIONAL_FIELDS = ("multiplier", "jitter_ratio", "budget_s")


@dataclass(frozen=True)
class RetryPolicy:
    """Validated parameters of a capped exponential backoff."""

    base_delay_s: float
    max_delay_s: float
    max_attempts: int
    multiplier: float = 2.0
    jitter_ratio: float = 0.0
    budget_s: float | None = None

    def __post_init__(self) -> None:
        base = _finite_number("base_delay_s", self.base_delay_s)
        cap = _finite_number("max_delay_s", self.max_delay_s)
        multiplier = _finite_number("multiplier", self.multiplier)
        jitter = _finite_number("jitter_ratio", self.jitter_ratio)
        if base < 0:
            raise ValueError("base_delay_s must be >= 0")
        if cap < base:
            raise ValueError("max_delay_s must be >= base_delay_s")
        if multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        if not 0 <= jitter <= 1:
            raise ValueError("jitter_ratio must be between 0 and 1")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise TypeError("max_attempts must be an int")
        if not 0 <= self.max_attempts <= MAX_ATTEMPTS_LIMIT:
            raise ValueError(f"max_attempts must be between 0 and {MAX_ATTEMPTS_LIMIT}")
        if self.budget_s is not None and _finite_number("budget_s", self.budget_s) < 0:
            raise ValueError("budget_s must be >= 0")


@dataclass(frozen=True)
class RetryAttempt:
    """Delay before one retry, with jitter bounds and cumulative totals."""

    attempt: int
    delay_s: float
    min_delay_s: float
    max_delay_s: float
    cumulative_min_s: float
    cumulative_max_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """All retry attempts of a policy, ordered by ascending attempt number."""

    policy: RetryPolicy
    attempts: tuple[RetryAttempt, ...]

    @property
    def total_min_s(self) -> float:
        """Best-case total wait across every attempt."""
        return self.attempts[-1].cumulative_min_s if self.attempts else 0.0

    @property
    def total_max_s(self) -> float:
        """Worst-case total wait across every attempt."""
        return self.attempts[-1].cumulative_max_s if self.attempts else 0.0

    @property
    def attempts_within_budget(self) -> int:
        """Number of leading attempts whose worst-case total fits the budget."""
        budget = self.policy.budget_s
        if budget is None:
            return len(self.attempts)
        return sum(1 for item in self.attempts if item.cumulative_max_s <= budget)

    @property
    def within_budget(self) -> bool:
        """Whether the worst-case total wait fits the budget (always true without one)."""
        return self.attempts_within_budget == len(self.attempts)


def compute_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Return the deterministic backoff schedule for ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    attempts: list[RetryAttempt] = []
    delay = float(policy.base_delay_s)
    cap = float(policy.max_delay_s)
    jitter = float(policy.jitter_ratio)
    cumulative_min = 0.0
    cumulative_max = 0.0
    for number in range(1, policy.max_attempts + 1):
        low = delay * (1 - jitter)
        high = min(delay * (1 + jitter), cap)
        cumulative_min += low
        cumulative_max += high
        attempts.append(RetryAttempt(number, delay, low, high, cumulative_min, cumulative_max))
        delay = min(delay * policy.multiplier, cap)
    return RetrySchedule(policy, tuple(attempts))


def policy_from_mapping(record: Mapping[str, object]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a mapping of field names to values.

    Raises ``TypeError`` when ``record`` is not a mapping or a field has the
    wrong type, and ``ValueError`` for unknown or missing fields and
    out-of-range values.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _REQUIRED_FIELDS + _OPTIONAL_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s): {', '.join(unknown)}")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise ValueError(f"missing field(s): {', '.join(missing)}")
    return RetryPolicy(**record)  # type: ignore[arg-type]


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)
