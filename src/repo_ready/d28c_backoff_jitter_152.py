"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Pure standard library.  :func:`compute_backoff_schedule` returns the sleep
delays (in seconds) to wait between retry attempts.  The delays follow
decorrelated jitter::

    delay[0] = base
    delay[i] = min(cap, uniform(base, delay[i-1] * 3))

where ``uniform`` is drawn from ``random.Random(seed)``, so the same inputs
always produce the same schedule.  Every delay is clamped to ``[base, cap]``.

The total of all delays is bounded by ``total_timeout``: the schedule is
truncated so that the sum never exceeds the budget, and the final delay is
shortened to fit exactly when needed.

Validation errors raise :class:`BackoffError` (a :class:`ValueError`).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = [
    "BackoffError",
    "BackoffPolicy",
    "BackoffSchedule",
    "compute_backoff_schedule",
]


class BackoffError(ValueError):
    """Raised when backoff parameters are malformed or out of range."""


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise BackoffError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated backoff parameters.

    - ``base``: first delay and lower bound of every later delay, seconds > 0.
    - ``cap``: upper bound for any single delay, seconds, ``>= base``.
    - ``max_attempts``: number of delays to produce, integer ``>= 0``.
    - ``total_timeout``: budget for the sum of all delays, seconds ``>= 0``.
    - ``seed``: integer seed for the jitter generator.
    """

    base: float
    cap: float
    max_attempts: int
    total_timeout: float
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_number(self.base, "base")
        cap = _check_number(self.cap, "cap")
        total = _check_number(self.total_timeout, "total_timeout")
        if base <= 0:
            raise BackoffError(f"base must be > 0, got {self.base!r}")
        if cap < base:
            raise BackoffError(f"cap must be >= base, got cap={self.cap!r} base={self.base!r}")
        if total < 0:
            raise BackoffError(f"total_timeout must be >= 0, got {self.total_timeout!r}")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise BackoffError(f"max_attempts must be an int, got {self.max_attempts!r}")
        if self.max_attempts < 0:
            raise BackoffError(f"max_attempts must be >= 0, got {self.max_attempts!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise BackoffError(f"seed must be an int, got {self.seed!r}")


@dataclass(frozen=True)
class BackoffSchedule:
    """The computed delays and their total.

    ``delays`` holds the sleep before each attempt, in order.
    ``total`` is ``sum(delays)``.
    ``truncated`` is True when fewer than ``max_attempts`` delays fit the
    ``total_timeout`` budget.
    """

    delays: tuple[float, ...]
    total: float
    truncated: bool


def compute_backoff_schedule(policy: BackoffPolicy) -> BackoffSchedule:
    """Return the deterministic, bounded, timeout-capped delay schedule.

    Raises :class:`BackoffError` when ``policy`` is not a
    :class:`BackoffPolicy`.
    """
    if not isinstance(policy, BackoffPolicy):
        raise BackoffError(f"policy must be a BackoffPolicy, got {type(policy).__name__}")

    rng = random.Random(policy.seed)
    base = float(policy.base)
    cap = float(policy.cap)
    budget = float(policy.total_timeout)

    delays: list[float] = []
    spent = 0.0
    previous = base
    truncated = False

    for index in range(policy.max_attempts):
        if index == 0:
            delay = base
        else:
            upper = min(cap, previous * 3)
            delay = rng.uniform(base, upper) if upper > base else base
            delay = min(cap, max(base, delay))

        remaining = budget - spent
        if delay > remaining:
            if remaining >= base:
                delay = remaining
            else:
                truncated = True
                break
        delays.append(delay)
        spent += delay
        previous = delay

    if len(delays) < policy.max_attempts:
        truncated = True

    total = math.fsum(delays)
    return BackoffSchedule(delays=tuple(delays), total=total, truncated=truncated)
