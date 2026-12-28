"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant ``d28c-182``.  ``BackoffPolicy`` describes a retry schedule;
``compute_schedule`` turns it into the tuple of waits between attempts.  Each
wait is drawn from ``[base_delay, previous * multiplier]`` (the "decorrelated
jitter" rule) and clipped to ``max_delay``, so the sequence grows roughly
exponentially but never exceeds the cap.  The draws come from
``random.Random(seed)``, so the same policy always yields the same schedule.

``total_timeout`` bounds the sum of all waits: the schedule is cut short, and
its last wait shortened, so that the total never exceeds that budget.

Invalid arguments raise ``BackoffError`` (a ``ValueError``) for out-of-range
values and ``TypeError`` for wrong types.  Booleans are never accepted as
numbers.  The standard library is the only dependency.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_ATTEMPTS",
    "BackoffError",
    "BackoffPolicy",
    "cap_to_timeout",
    "compute_schedule",
]

MAX_ATTEMPTS = 100_000
"""Upper bound on ``BackoffPolicy.max_attempts`` (guards against huge allocations)."""

_DEFAULT_MULTIPLIER = 3.0


class BackoffError(ValueError):
    """Raised when a backoff argument has an invalid value."""


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools, non-numbers and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise BackoffError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise BackoffError(f"{name} must be finite")
    return number


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Retry policy.

    ``max_attempts`` counts total attempts, so ``max_attempts - 1`` waits are
    scheduled.  ``total_timeout`` of ``None`` means no overall cap.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    total_timeout: float | None = None
    multiplier: float = _DEFAULT_MULTIPLIER
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_real("base_delay", self.base_delay)
        cap = _check_real("max_delay", self.max_delay)
        multiplier = _check_real("multiplier", self.multiplier)
        attempts = _check_int("max_attempts", self.max_attempts)
        _check_int("seed", self.seed)
        if base <= 0:
            raise BackoffError("base_delay must be greater than 0")
        if cap < base:
            raise BackoffError("max_delay must be greater than or equal to base_delay")
        if multiplier < 1.0:
            raise BackoffError("multiplier must be at least 1")
        if not 1 <= attempts <= MAX_ATTEMPTS:
            raise BackoffError(f"max_attempts must be between 1 and {MAX_ATTEMPTS}")
        if self.total_timeout is not None:
            timeout = _check_real("total_timeout", self.total_timeout)
            if timeout <= 0:
                raise BackoffError("total_timeout must be greater than 0 when given")


def cap_to_timeout(delays: Sequence[float], total_timeout: float) -> tuple[float, ...]:
    """Trim ``delays`` (in order) so their sum does not exceed ``total_timeout``.

    The last kept wait is shortened to the remaining budget; any waits after
    the budget is spent are dropped.  An empty input gives an empty tuple.
    """
    if isinstance(delays, (str, bytes)) or not isinstance(delays, Sequence):
        raise TypeError("delays must be a sequence of numbers")
    budget = _check_real("total_timeout", total_timeout)
    if budget <= 0:
        raise BackoffError("total_timeout must be greater than 0")
    kept: list[float] = []
    remaining = budget
    for index, raw in enumerate(delays):
        wait = _check_real(f"delays[{index}]", raw)
        if wait < 0:
            raise BackoffError(f"delays[{index}] must not be negative")
        if remaining <= 0:
            break
        take = min(wait, remaining)
        kept.append(take)
        remaining -= take
    return tuple(kept)


def compute_schedule(policy: BackoffPolicy) -> tuple[float, ...]:
    """Return the waits between attempts for ``policy``, in attempt order.

    The result has at most ``max_attempts - 1`` entries, each within
    ``[base_delay, max_delay]`` (the first wait is exactly ``base_delay``), and
    their sum is at most ``total_timeout`` when one is set.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError("policy must be a BackoffPolicy")
    base = float(policy.base_delay)
    cap = float(policy.max_delay)
    multiplier = float(policy.multiplier)
    rng = random.Random(policy.seed)

    waits: list[float] = []
    previous = base
    for _ in range(policy.max_attempts - 1):
        if not waits:
            wait = base
        else:
            upper = min(cap, previous * multiplier)
            wait = min(cap, rng.uniform(base, max(base, upper)))
        waits.append(wait)
        previous = wait

    if policy.total_timeout is None:
        return tuple(waits)
    return cap_to_timeout(waits, policy.total_timeout)
