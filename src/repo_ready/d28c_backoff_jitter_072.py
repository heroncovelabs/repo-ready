"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant d28c-072. Standard library only.

Delays follow the "decorrelated jitter" scheme::

    delay[0] = base
    delay[n] = min(max_delay, uniform(base, delay[n-1] * 3))

The random draws come from ``random.Random(seed)``, so the same policy and seed
always produce the same schedule. ``total_timeout`` caps the sum of all delays:
the last admitted delay is clipped to the remaining budget and the schedule
stops once the budget is used up.

Errors:
    * ``TypeError`` when an argument has the wrong type (bool is never accepted
      as a number or an int).
    * ``BackoffError`` (a ``ValueError`` subclass) when a value has the right
      type but is out of range, non-finite, or too large to represent.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

__all__ = [
    "BackoffError",
    "BackoffDelay",
    "BackoffPolicy",
    "BackoffSchedule",
    "compute_schedule",
    "decorrelated_step",
]


class BackoffError(ValueError):
    """Raised when a backoff argument has an invalid value."""


def _check_number(name: str, value: object) -> float:
    """Return ``value`` as a finite float, or raise a typed error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise BackoffError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise BackoffError(f"{name} must be finite, got {number!r}")
    return number


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class BackoffDelay:
    """One admitted retry delay.

    ``attempt`` is 1-based, ``delay`` is the sleep in seconds, and
    ``elapsed`` is the cumulative sleep including this delay.
    """

    attempt: int
    delay: float
    elapsed: float

    def __post_init__(self) -> None:
        _check_int("attempt", self.attempt)
        if self.attempt < 1:
            raise BackoffError(f"attempt must be >= 1, got {self.attempt}")
        delay = _check_number("delay", self.delay)
        elapsed = _check_number("elapsed", self.elapsed)
        if delay < 0 or elapsed < 0:
            raise BackoffError("delay and elapsed must be >= 0")
        if elapsed < delay:
            raise BackoffError("elapsed must be >= delay")
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "elapsed", elapsed)


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters for a backoff schedule.

    * ``base_delay``: first delay and lower bound of every jittered delay (> 0).
    * ``max_delay``: upper bound for any single delay (>= ``base_delay``).
    * ``max_attempts``: maximum number of delays produced (>= 1).
    * ``total_timeout``: cap on the sum of all delays (> 0), or ``None`` for no cap.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    total_timeout: float | None = None

    def __post_init__(self) -> None:
        base = _check_number("base_delay", self.base_delay)
        cap = _check_number("max_delay", self.max_delay)
        attempts = _check_int("max_attempts", self.max_attempts)
        if base <= 0:
            raise BackoffError(f"base_delay must be > 0, got {base!r}")
        if cap < base:
            raise BackoffError(f"max_delay ({cap!r}) must be >= base_delay ({base!r})")
        if attempts < 1:
            raise BackoffError(f"max_attempts must be >= 1, got {attempts}")
        if self.total_timeout is not None:
            timeout = _check_number("total_timeout", self.total_timeout)
            if timeout <= 0:
                raise BackoffError(f"total_timeout must be > 0, got {timeout!r}")
            object.__setattr__(self, "total_timeout", timeout)
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)


@dataclass(frozen=True)
class BackoffSchedule:
    """An ordered, immutable sequence of admitted delays."""

    delays: tuple[BackoffDelay, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.delays, tuple):
            raise TypeError("delays must be a tuple of BackoffDelay")
        previous = 0.0
        for index, record in enumerate(self.delays, start=1):
            if not isinstance(record, BackoffDelay):
                raise TypeError(f"delays[{index - 1}] must be a BackoffDelay")
            if record.attempt != index:
                raise BackoffError(f"delays[{index - 1}] has attempt {record.attempt}, expected {index}")
            if record.elapsed < previous:
                raise BackoffError("elapsed values must be non-decreasing")
            previous = record.elapsed

    @property
    def total(self) -> float:
        """Total sleep time across the schedule."""
        return self.delays[-1].elapsed if self.delays else 0.0

    def __len__(self) -> int:
        return len(self.delays)

    def seconds(self) -> tuple[float, ...]:
        """Return the delay values in order."""
        return tuple(record.delay for record in self.delays)


def decorrelated_step(previous: float, base_delay: float, max_delay: float, rng: random.Random) -> float:
    """Return the next decorrelated-jitter delay after ``previous``.

    The result is ``min(max_delay, uniform(base_delay, previous * 3))``. When
    ``previous * 3`` is below ``base_delay`` the result is ``base_delay``.
    """
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be a random.Random instance")
    prev = _check_number("previous", previous)
    base = _check_number("base_delay", base_delay)
    cap = _check_number("max_delay", max_delay)
    if base <= 0:
        raise BackoffError(f"base_delay must be > 0, got {base!r}")
    if cap < base:
        raise BackoffError(f"max_delay ({cap!r}) must be >= base_delay ({base!r})")
    if prev < 0:
        raise BackoffError(f"previous must be >= 0, got {prev!r}")
    upper = prev * 3
    if upper <= base:
        return min(cap, base)
    return min(cap, rng.uniform(base, upper))


def compute_schedule(policy: BackoffPolicy, seed: int) -> BackoffSchedule:
    """Compute the deterministic delay schedule for ``policy`` and ``seed``.

    Up to ``policy.max_attempts`` delays are produced. If ``total_timeout`` is
    set, the schedule never sums past it: the delay that crosses the budget is
    clipped to the remaining time, and no further delays are produced.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(f"policy must be a BackoffPolicy, not {type(policy).__name__}")
    _check_int("seed", seed)
    rng = random.Random(seed)
    records: list[BackoffDelay] = []
    previous = policy.base_delay
    elapsed = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        if attempt == 1:
            raw = policy.base_delay
        else:
            raw = decorrelated_step(previous, policy.base_delay, policy.max_delay, rng)
        previous = raw
        delay = raw
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if remaining <= 0:
                break
            delay = min(delay, remaining)
        elapsed = elapsed + delay
        records.append(BackoffDelay(attempt=attempt, delay=delay, elapsed=elapsed))
        if policy.total_timeout is not None and elapsed >= policy.total_timeout:
            break
    return BackoffSchedule(delays=tuple(records))
