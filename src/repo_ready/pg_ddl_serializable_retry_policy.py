"""Bounded, jittered backoff schedules for retrying PostgreSQL transactions.

DDL and data changes that run under ``SERIALIZABLE`` isolation can abort with
SQLSTATE ``40001`` (``serialization_failure``) or ``40P01``
(``deadlock_detected``).  Both are safe to retry by re-running the whole
transaction; every other SQLSTATE is not retried by this policy.

A :class:`RetryPolicy` describes exponential backoff: retry ``n`` (1-based) has
a ceiling of ``min(max_delay_s, base_delay_s * multiplier ** (n - 1))``, and
the actual delay is drawn from ``[ceiling * (1 - jitter_ratio), ceiling]``.
:func:`backoff_schedule` turns a policy, an SQLSTATE and an integer seed into
the full list of delays.  Jitter comes from a private :class:`random.Random`
seeded with ``seed``, so the same inputs always produce the same schedule.
The schedule is bounded by ``max_retries`` and, optionally, by
``max_total_delay_s``: a retry whose delay would push the cumulative wait past
that budget is dropped along with every later retry.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

SERIALIZATION_FAILURE = "40001"
DEADLOCK_DETECTED = "40P01"

RETRYABLE_SQLSTATES: dict[str, str] = {
    SERIALIZATION_FAILURE: "serialization_failure",
    DEADLOCK_DETECTED: "deadlock_detected",
}

_SQLSTATE_LENGTH = 5
_DELAY_PRECISION = 6


class RetryPolicyError(ValueError):
    """Raised for invalid policy settings, SQLSTATE codes or seeds."""


def normalize_sqlstate(sqlstate: str) -> str:
    """Return ``sqlstate`` stripped and upper-cased, validating its shape.

    A SQLSTATE is exactly five ASCII letters or digits.
    """
    if not isinstance(sqlstate, str):
        raise RetryPolicyError("sqlstate must be a string")
    code = sqlstate.strip().upper()
    if len(code) != _SQLSTATE_LENGTH or not (code.isascii() and code.isalnum()):
        raise RetryPolicyError(f"invalid SQLSTATE {sqlstate!r}: expected 5 letters or digits")
    return code


def is_retryable(sqlstate: str) -> bool:
    """Return whether ``sqlstate`` is a transaction-retryable failure."""
    return normalize_sqlstate(sqlstate) in RETRYABLE_SQLSTATES


def _require_number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryPolicyError(f"{name} must be a number")
    if not math.isfinite(value):
        raise RetryPolicyError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff settings; invalid values raise :class:`RetryPolicyError`.

    ``max_retries`` counts retries after the first attempt, so a policy with
    ``max_retries=3`` allows at most four executions of the transaction.
    """

    base_delay_s: float = 0.05
    max_delay_s: float = 2.0
    multiplier: float = 2.0
    max_retries: int = 5
    jitter_ratio: float = 0.5
    max_total_delay_s: float | None = None

    def __post_init__(self) -> None:
        base = _require_number("base_delay_s", self.base_delay_s)
        cap = _require_number("max_delay_s", self.max_delay_s)
        multiplier = _require_number("multiplier", self.multiplier)
        jitter = _require_number("jitter_ratio", self.jitter_ratio)
        if base <= 0:
            raise RetryPolicyError("base_delay_s must be positive")
        if cap < base:
            raise RetryPolicyError("max_delay_s must be at least base_delay_s")
        if multiplier < 1:
            raise RetryPolicyError("multiplier must be at least 1")
        if not 0 <= jitter <= 1:
            raise RetryPolicyError("jitter_ratio must be between 0 and 1")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise RetryPolicyError("max_retries must be an integer")
        if self.max_retries < 0:
            raise RetryPolicyError("max_retries must not be negative")
        if self.max_total_delay_s is not None:
            budget = _require_number("max_total_delay_s", self.max_total_delay_s)
            if budget <= 0:
                raise RetryPolicyError("max_total_delay_s must be positive")
            object.__setattr__(self, "max_total_delay_s", budget)
        object.__setattr__(self, "base_delay_s", base)
        object.__setattr__(self, "max_delay_s", cap)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "jitter_ratio", jitter)

    def ceiling(self, retry: int) -> float:
        """Return the un-jittered delay ceiling for 1-based ``retry``."""
        if isinstance(retry, bool) or not isinstance(retry, int) or retry < 1:
            raise RetryPolicyError("retry must be a positive integer")
        # Compare exponents in log space so large retry numbers cannot overflow.
        exponent = retry - 1
        if self.multiplier > 1 and exponent * math.log(self.multiplier) >= math.log(
            self.max_delay_s / self.base_delay_s
        ):
            return self.max_delay_s
        return min(self.max_delay_s, self.base_delay_s * self.multiplier**exponent)


@dataclass(frozen=True)
class RetryDelay:
    """One scheduled wait before re-running the transaction."""

    retry: int
    ceiling_s: float
    delay_s: float
    cumulative_s: float


def backoff_schedule(sqlstate: str, policy: RetryPolicy, seed: int) -> tuple[RetryDelay, ...]:
    """Return the deterministic backoff schedule for a failure with ``sqlstate``.

    Non-retryable SQLSTATEs yield an empty schedule.  Delays are rounded to
    microseconds; ``cumulative_s`` is the running total of rounded delays.
    """
    code = normalize_sqlstate(sqlstate)
    if not isinstance(policy, RetryPolicy):
        raise RetryPolicyError("policy must be a RetryPolicy")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RetryPolicyError("seed must be an integer")
    if code not in RETRYABLE_SQLSTATES:
        return ()

    rng = random.Random(seed)
    schedule: list[RetryDelay] = []
    total = 0.0
    for retry in range(1, policy.max_retries + 1):
        ceiling = policy.ceiling(retry)
        delay = round(ceiling * (1 - policy.jitter_ratio * rng.random()), _DELAY_PRECISION)
        cumulative = round(total + delay, _DELAY_PRECISION)
        if policy.max_total_delay_s is not None and cumulative > policy.max_total_delay_s:
            break
        schedule.append(RetryDelay(retry, ceiling, delay, cumulative))
        total = cumulative
    return tuple(schedule)
