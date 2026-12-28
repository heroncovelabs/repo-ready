"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

:func:`backoff_schedule` turns a :class:`BackoffPolicy` into the delays to wait
between attempts.  Each delay follows the "decorrelated jitter" rule::

    delay[0] = base_delay
    delay[n] = min(max_delay, uniform(base_delay, 3 * delay[n - 1]))

The uniform draws come from :class:`random.Random` seeded with
``policy.seed``, so the same policy always yields the same schedule.  When
``total_timeout`` is set, the schedule is cut so that the sum of its delays
never exceeds it; the last delay is shortened to fit the remaining budget.

Only the Python standard library is used.  Every argument is validated before
use: wrong types raise :class:`TypeError`, out-of-range or non-finite numbers
raise :class:`ValueError`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = [
    "MAX_ATTEMPTS",
    "BackoffPolicy",
    "BackoffStep",
    "backoff_schedule",
]

#: Upper bound on ``max_attempts``; keeps schedules small and bounded.
MAX_ATTEMPTS = 10_000


def _check_real(name: str, value: object, *, allow_none: bool = False) -> float | None:
    """Return ``value`` as a finite float, or raise on wrong type / value."""
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be represented as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters for a backoff schedule.

    Attributes:
        base_delay: First delay and lower bound of every jittered delay (> 0).
        max_delay: Upper bound for any single delay (>= ``base_delay``).
        max_attempts: Total number of attempts (1 to :data:`MAX_ATTEMPTS`).
            The schedule holds at most ``max_attempts - 1`` delays.
        total_timeout: Optional cap on the sum of all delays (> 0), or ``None``
            for no cap.
        seed: Integer seed for the jitter generator.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_real("base_delay", self.base_delay)
        cap = _check_real("max_delay", self.max_delay)
        timeout = _check_real("total_timeout", self.total_timeout, allow_none=True)
        assert base is not None and cap is not None

        if base <= 0:
            raise ValueError(f"base_delay must be > 0, got {base!r}")
        if cap < base:
            raise ValueError(f"max_delay ({cap!r}) must be >= base_delay ({base!r})")
        if timeout is not None and timeout <= 0:
            raise ValueError(f"total_timeout must be > 0, got {timeout!r}")

        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise TypeError(f"max_attempts must be an int, got {type(self.max_attempts).__name__}")
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS:
            raise ValueError(f"max_attempts must be between 1 and {MAX_ATTEMPTS}, got {self.max_attempts}")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")

        # Store normalised floats so equal policies compare equal.
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "total_timeout", timeout)


@dataclass(frozen=True)
class BackoffStep:
    """One wait between two attempts.

    Attributes:
        attempt: 1-based number of the attempt that precedes this wait.
        delay: Seconds to wait before the next attempt.
        elapsed: Sum of all delays up to and including this one.
    """

    attempt: int
    delay: float
    elapsed: float


def backoff_schedule(policy: BackoffPolicy) -> tuple[BackoffStep, ...]:
    """Return the waits between attempts for ``policy``, in order.

    The result is empty when ``max_attempts`` is 1 or when the timeout leaves
    no room for even one delay.  The sum of ``delay`` values never exceeds
    ``policy.total_timeout``.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(f"policy must be a BackoffPolicy, got {type(policy).__name__}")

    rng = random.Random(policy.seed)
    steps: list[BackoffStep] = []
    previous = policy.base_delay
    elapsed = 0.0

    for attempt in range(1, policy.max_attempts):
        if attempt == 1:
            delay = policy.base_delay
        else:
            upper = min(policy.max_delay, previous * 3.0)
            delay = rng.uniform(policy.base_delay, upper)
            delay = min(max(delay, policy.base_delay), policy.max_delay)

        clipped = False
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if remaining <= 0:
                break
            if delay >= remaining:
                delay = remaining
                clipped = True

        elapsed += delay
        steps.append(BackoffStep(attempt=attempt, delay=delay, elapsed=elapsed))
        if clipped:
            # The budget is spent; float rounding must not add a sliver step.
            break
        previous = delay

    return tuple(steps)
