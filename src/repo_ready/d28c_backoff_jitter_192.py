"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_backoff_delays`` turns a :class:`BackoffPolicy` into a tuple of
retry delays in seconds.  Each delay is drawn from a ``random.Random`` seeded
by the policy, so the same policy always yields the same schedule.

Decorrelated jitter: the first delay is drawn from ``[base_delay, base_delay *
multiplier]``; every later delay is drawn from ``[base_delay, previous *
multiplier]``, and every delay is clipped to ``max_delay``.  The ceiling
therefore grows exponentially until it reaches ``max_delay``.

``total_timeout`` caps the sum of the returned delays.  The schedule is a
prefix: the first delay that would push the running total past the cap ends
it, so no later delay is returned either.

All inputs are validated up front and malformed values raise
:class:`BackoffError` (a ``ValueError``), or ``TypeError`` for a wrong type.
Error messages never echo the offending value.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = ["BackoffError", "BackoffPolicy", "compute_backoff_delays", "total_delay"]


class BackoffError(ValueError):
    """Raised when a backoff policy holds an invalid value."""


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise BackoffError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise BackoffError(f"{name} must be a finite number")
    return number


def _check_int(name: str, value: object) -> int:
    """Return ``value`` if it is a plain ``int``; bools are rejected."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters of a bounded, seeded, jittered backoff schedule.

    Attributes:
        base_delay: Lower bound of every delay, in seconds (finite, >= 0).
        max_delay: Upper bound of every delay, in seconds (finite, >= base_delay).
        max_attempts: Number of delays to produce (int, >= 0).
        multiplier: Growth factor of the jitter ceiling (finite, >= 1).
        total_timeout: Cap on the sum of all delays in seconds (finite, >= 0),
            or ``None`` for no cap.
        seed: Integer seed for the jitter generator.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 2.0
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_real("base_delay", self.base_delay)
        cap = _check_real("max_delay", self.max_delay)
        mult = _check_real("multiplier", self.multiplier)
        attempts = _check_int("max_attempts", self.max_attempts)
        _check_int("seed", self.seed)
        if base < 0:
            raise BackoffError("base_delay must be >= 0")
        if cap < base:
            raise BackoffError("max_delay must be >= base_delay")
        if mult < 1:
            raise BackoffError("multiplier must be >= 1")
        if attempts < 0:
            raise BackoffError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            timeout = _check_real("total_timeout", self.total_timeout)
            if timeout < 0:
                raise BackoffError("total_timeout must be >= 0")


def compute_backoff_delays(policy: BackoffPolicy) -> tuple[float, ...]:
    """Return the deterministic retry delays for ``policy``, in attempt order.

    Every delay lies within ``[base_delay, max_delay]``.  The tuple has at most
    ``max_attempts`` items and its sum does not exceed ``total_timeout``.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError("policy must be a BackoffPolicy")

    base = float(policy.base_delay)
    cap = float(policy.max_delay)
    mult = float(policy.multiplier)
    timeout = None if policy.total_timeout is None else float(policy.total_timeout)

    rng = random.Random(policy.seed)
    delays: list[float] = []
    elapsed = 0.0
    previous = base
    for _ in range(policy.max_attempts):
        upper = min(cap, previous * mult)
        delay = base + (upper - base) * rng.random()
        delay = min(max(delay, base), upper)
        if timeout is not None and elapsed + delay > timeout:
            break
        delays.append(delay)
        elapsed += delay
        previous = delay
    return tuple(delays)


def total_delay(delays: tuple[float, ...]) -> float:
    """Return the sum of a schedule produced by :func:`compute_backoff_delays`.

    Raises ``TypeError`` if ``delays`` is not a tuple of real numbers and
    ``BackoffError`` if any element is not finite or is negative.
    """
    if not isinstance(delays, tuple):
        raise TypeError("delays must be a tuple")
    total = 0.0
    for item in delays:
        value = _check_real("delay", item)
        if value < 0:
            raise BackoffError("delay must be >= 0")
        total += value
    if not math.isfinite(total):
        raise BackoffError("sum of delays must be finite")
    return total
