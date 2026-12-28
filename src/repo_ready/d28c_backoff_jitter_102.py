"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_backoff_schedule`` turns a validated ``BackoffPolicy`` into the
sequence of sleep delays a retry loop should use.  Delay ``n`` is drawn from
``[base_delay, min(max_delay, 3 * delay[n-1])]`` (the "decorrelated jitter"
scheme), with ``delay[-1]`` taken as ``base_delay``.  The draws come from a
``random.Random`` seeded with ``policy.seed``, so the same policy always yields
the same schedule.

``total_timeout`` caps the sum of all delays.  The schedule is cut short, and
its last delay shortened, so that the exact sum of the returned delays never
exceeds the budget.  ``BackoffSchedule.truncated`` reports whether fewer than
``max_attempts`` delays were produced because of that cap.

Invalid values raise ``TypeError`` when the type is wrong (including ``bool``)
and ``BackoffError`` (a ``ValueError``) when the value is out of range,
non-finite, or too large to represent as a float.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "BackoffError",
    "BackoffPolicy",
    "BackoffSchedule",
    "compute_backoff_schedule",
]


class BackoffError(ValueError):
    """Raised when a backoff policy holds an out-of-range or unrepresentable value."""


def _as_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise BackoffError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise BackoffError(f"{name} must be finite")
    return number


def _as_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """A validated backoff policy record.

    ``base_delay`` must be positive and ``max_delay`` must be at least
    ``base_delay``.  ``max_attempts`` is the maximum number of delays (``0`` is
    allowed).  ``total_timeout`` is the total delay budget in seconds, or
    ``None`` for no budget; ``0`` is allowed and yields an empty schedule.
    ``seed`` is any int.  Numeric fields are normalised to ``float`` on
    construction.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    seed: int
    total_timeout: float | None = None

    def __post_init__(self) -> None:
        base = _as_float("base_delay", self.base_delay)
        cap = _as_float("max_delay", self.max_delay)
        attempts = _as_int("max_attempts", self.max_attempts)
        seed = _as_int("seed", self.seed)
        if base <= 0.0:
            raise BackoffError("base_delay must be greater than 0")
        if cap < base:
            raise BackoffError("max_delay must be greater than or equal to base_delay")
        if attempts < 0:
            raise BackoffError("max_attempts must be greater than or equal to 0")
        timeout: float | None = None
        if self.total_timeout is not None:
            timeout = _as_float("total_timeout", self.total_timeout)
            if timeout < 0.0:
                raise BackoffError("total_timeout must be greater than or equal to 0")
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "max_attempts", attempts)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "total_timeout", timeout)


@dataclass(frozen=True)
class BackoffSchedule:
    """The delays produced for a policy, in attempt order.

    ``total_delay`` is the float rounding of the exact sum of ``delays``, which
    never exceeds ``total_timeout`` when a budget was given.
    """

    delays: tuple[float, ...]
    total_delay: float
    truncated: bool


def _fit_to_budget(delay: float, remaining: Fraction) -> float:
    """Return the largest float <= ``delay`` whose exact value fits ``remaining``."""
    if Fraction(delay) <= remaining:
        return delay
    fitted = float(remaining)
    while Fraction(fitted) > remaining:
        fitted = math.nextafter(fitted, 0.0)
    return fitted


def compute_backoff_schedule(policy: BackoffPolicy) -> BackoffSchedule:
    """Compute the deterministic delay schedule for ``policy``."""
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(f"policy must be a BackoffPolicy, not {type(policy).__name__}")

    rng = random.Random(policy.seed)
    budget = None if policy.total_timeout is None else Fraction(policy.total_timeout)

    delays: list[float] = []
    spent = Fraction(0)
    previous = policy.base_delay
    truncated = False
    for _ in range(policy.max_attempts):
        upper = min(policy.max_delay, 3.0 * previous)
        delay = policy.base_delay + (upper - policy.base_delay) * rng.random()
        delay = min(upper, max(policy.base_delay, delay))
        if budget is not None:
            remaining = budget - spent
            fitted = _fit_to_budget(delay, remaining)
            if fitted < delay:
                truncated = True
                if fitted <= 0.0:
                    break
                delay = fitted
        delays.append(delay)
        spent += Fraction(delay)
        previous = delay
        if budget is not None and spent == budget and len(delays) < policy.max_attempts:
            truncated = True
            break

    try:
        total = float(spent)
    except OverflowError as exc:
        raise BackoffError("total of delays is too large to represent as a float") from exc
    return BackoffSchedule(delays=tuple(delays), total_delay=total, truncated=truncated)
