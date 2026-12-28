"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_backoff_delays`` returns the sleep durations to use between
attempts.  Each delay follows the decorrelated-jitter rule

    delay[0] = uniform(base_delay, base_delay * 3)
    delay[n] = uniform(base_delay, delay[n-1] * 3)

with every value clamped to ``max_delay``.  The random draws come from
``random.Random(seed)``, so the same policy always yields the same tuple.

``total_timeout`` caps the sum of all delays: the schedule is cut short, and
the last delay shortened, so the returned delays never exceed the budget.

Invalid arguments raise ``TypeError`` when the type is wrong and ``ValueError``
when the value is out of range.  Booleans are never accepted as numbers.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = ["BackoffPolicy", "compute_backoff_delays"]


def _check_number(name: str, value: object, *, minimum: float) -> float:
    """Return ``value`` as a finite float that is at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return number


def _check_int(name: str, value: object, *, minimum: int | None) -> int:
    """Return ``value`` as an int, at least ``minimum`` when one is given."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters for one backoff schedule.

    - ``base_delay``: lower bound of every delay, in seconds (``>= 0``).
    - ``max_delay``: upper bound of every delay, in seconds (``>= base_delay``).
    - ``max_attempts``: total attempts including the first (``>= 1``); the
      schedule holds at most ``max_attempts - 1`` delays.
    - ``total_timeout``: budget for the sum of all delays in seconds
      (``>= 0``), or ``None`` for no total cap.
    - ``seed``: integer seed for the jitter generator.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_number("base_delay", self.base_delay, minimum=0.0)
        maximum = _check_number("max_delay", self.max_delay, minimum=0.0)
        if maximum < base:
            raise ValueError("max_delay must be at least base_delay")
        _check_int("max_attempts", self.max_attempts, minimum=1)
        if self.total_timeout is not None:
            _check_number("total_timeout", self.total_timeout, minimum=0.0)
        _check_int("seed", self.seed, minimum=None)
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", maximum)
        if self.total_timeout is not None:
            object.__setattr__(self, "total_timeout", float(self.total_timeout))


def compute_backoff_delays(policy: BackoffPolicy) -> tuple[float, ...]:
    """Return the ordered delays (seconds) to sleep between attempts.

    The result has at most ``policy.max_attempts - 1`` entries.  When
    ``total_timeout`` is set, the delays sum to no more than that budget; the
    delay that crosses the budget is shortened to fit and no later delay is
    produced.  The result is empty for ``max_attempts == 1`` or a zero budget.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError("policy must be a BackoffPolicy")

    rng = random.Random(policy.seed)
    base = policy.base_delay
    maximum = policy.max_delay
    budget = policy.total_timeout

    delays: list[float] = []
    previous = base
    spent = 0.0
    for _ in range(policy.max_attempts - 1):
        upper = min(maximum, previous * 3.0)
        delay = min(maximum, rng.uniform(base, upper))
        if budget is not None:
            remaining = budget - spent
            if remaining <= 0.0:
                break
            if delay >= remaining:
                delays.append(remaining)
                break
        delays.append(delay)
        spent += delay
        previous = delay
    return tuple(delays)
