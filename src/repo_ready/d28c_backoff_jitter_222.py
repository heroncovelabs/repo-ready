"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

The delay sequence follows the "decorrelated jitter" scheme::

    delay[0] = uniform(base, 3 * base)              capped at ``cap_s``
    delay[n] = uniform(base, 3 * delay[n - 1])      capped at ``cap_s``

Randomness comes from ``random.Random(seed)``, so the same policy and seed
always produce the same schedule.  An optional ``total_timeout_s`` bounds the
sum of all delays: the schedule is shortened, and its last delay clamped, so
that the total never exceeds the budget.

Every public function validates its arguments before use and raises
``TypeError`` for values of the wrong type and ``ValueError`` for values of the
right type that are out of range (including non-finite floats and integers too
large to represent as floats).  Booleans are never accepted as numbers.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BackoffPolicy",
    "BackoffSchedule",
    "compute_backoff_schedule",
    "compute_backoff_schedules",
]


def _check_seconds(name: str, value: object, *, allow_zero: bool) -> float:
    """Return ``value`` as a finite float number of seconds, or raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be represented") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number < 0 or (number == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}")
    return number


def _check_int(name: str, value: object, *, minimum: int) -> int:
    """Return ``value`` as an int that is at least ``minimum``, or raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters of a bounded backoff schedule.

    Attributes:
        base_s: Smallest delay in seconds; must be positive and finite.
        cap_s: Largest single delay in seconds; must be finite and >= ``base_s``.
        max_attempts: Total number of attempts (>= 1).  The schedule holds
            ``max_attempts - 1`` delays, one before each retry.
        total_timeout_s: Optional budget for the sum of all delays, positive
            and finite.  ``None`` means no total cap.
    """

    base_s: float
    cap_s: float
    max_attempts: int
    total_timeout_s: float | None = None

    def __post_init__(self) -> None:
        base = _check_seconds("base_s", self.base_s, allow_zero=False)
        cap = _check_seconds("cap_s", self.cap_s, allow_zero=False)
        if cap < base:
            raise ValueError("cap_s must be greater than or equal to base_s")
        _check_int("max_attempts", self.max_attempts, minimum=1)
        if self.total_timeout_s is not None:
            _check_seconds("total_timeout_s", self.total_timeout_s, allow_zero=False)
        # Normalise numeric fields to float so equal policies compare equal.
        object.__setattr__(self, "base_s", base)
        object.__setattr__(self, "cap_s", cap)
        if self.total_timeout_s is not None:
            object.__setattr__(self, "total_timeout_s", float(self.total_timeout_s))


@dataclass(frozen=True)
class BackoffSchedule:
    """The delays computed for one seed.

    Attributes:
        seed: The seed used.
        delays: Delays in seconds, in the order they are slept.
        total_s: Sum of ``delays``.
        truncated: True when the total timeout cut the schedule short or
            clamped its last delay.
    """

    seed: int
    delays: tuple[float, ...]
    total_s: float
    truncated: bool


def compute_backoff_schedule(policy: BackoffPolicy, seed: int) -> BackoffSchedule:
    """Compute the deterministic, bounded delay schedule for ``seed``.

    Raises:
        TypeError: If ``policy`` is not a ``BackoffPolicy`` or ``seed`` is not
            an int.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(f"policy must be a BackoffPolicy, not {type(policy).__name__}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, not {type(seed).__name__}")

    rng = random.Random(seed)
    base = policy.base_s
    cap = policy.cap_s
    budget = policy.total_timeout_s

    delays: list[float] = []
    total = 0.0
    truncated = False
    previous = base
    for _ in range(policy.max_attempts - 1):
        delay = min(cap, rng.uniform(base, 3.0 * previous))
        previous = delay
        if budget is not None:
            remaining = budget - total
            if remaining <= 0.0:
                truncated = True
                break
            if delay >= remaining:
                delay = remaining
                truncated = True
        delays.append(delay)
        total += delay
        if truncated:
            break

    return BackoffSchedule(
        seed=seed,
        delays=tuple(delays),
        total_s=sum(delays),
        truncated=truncated,
    )


def compute_backoff_schedules(
    policy: BackoffPolicy, seeds: Iterable[int]
) -> tuple[BackoffSchedule, ...]:
    """Compute one schedule per seed, returned in the order the seeds were given.

    An empty ``seeds`` iterable yields an empty tuple.

    Raises:
        TypeError: If ``policy`` is not a ``BackoffPolicy``, ``seeds`` is not an
            iterable (strings and bytes are rejected), or any seed is not an int.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(f"policy must be a BackoffPolicy, not {type(policy).__name__}")
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Iterable):
        raise TypeError("seeds must be an iterable of ints")
    return tuple(compute_backoff_schedule(policy, seed) for seed in seeds)
