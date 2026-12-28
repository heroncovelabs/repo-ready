"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant d28c-022.  ``compute_schedule`` turns a ``BackoffPolicy`` into the
sequence of sleep delays a retry loop should use.  Each delay is drawn with
"decorrelated jitter"::

    delay[0] = base_delay
    delay[n] = min(max_delay, uniform(base_delay, delay[n-1] * multiplier))

so every delay lies in ``[base_delay, max_delay]`` and the upper envelope grows
exponentially until it reaches ``max_delay``.  Randomness comes from
``random.Random(seed)``, so the same policy always yields the same schedule.

When ``total_timeout`` is set, the sum of all delays never exceeds it: the
delay that would cross the budget is shortened to the remaining budget and no
further delays are produced.

Invalid arguments raise ``TypeError`` when the type is wrong (including
``bool`` where a number is expected) and ``ValueError`` when the value is out
of range, non-finite, or too large to represent as a float.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "BackoffPolicy",
    "BackoffSchedule",
    "compute_schedule",
    "compute_schedules",
]

_DEFAULT_BASE_DELAY = 0.1
_DEFAULT_MAX_DELAY = 30.0
_DEFAULT_MULTIPLIER = 3.0
_DEFAULT_MAX_ATTEMPTS = 5
_DEFAULT_SEED = 0


def _check_number(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting wrong types and bools."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters of one retry schedule.

    - ``base_delay``: first delay and lower bound of every delay, > 0 seconds.
    - ``max_delay``: upper bound of every delay, >= ``base_delay``.
    - ``multiplier``: growth factor of the jitter window, >= 1.
    - ``max_attempts``: number of delays produced at most, >= 1.
    - ``total_timeout``: cap on the sum of all delays in seconds, > 0, or
      ``None`` for no cap.
    - ``seed``: integer seed for the jitter generator.

    Numeric fields are stored as floats after validation.
    """

    base_delay: float = _DEFAULT_BASE_DELAY
    max_delay: float = _DEFAULT_MAX_DELAY
    multiplier: float = _DEFAULT_MULTIPLIER
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS
    total_timeout: float | None = None
    seed: int = _DEFAULT_SEED

    def __post_init__(self) -> None:
        self.validate()
        object.__setattr__(self, "base_delay", float(self.base_delay))
        object.__setattr__(self, "max_delay", float(self.max_delay))
        object.__setattr__(self, "multiplier", float(self.multiplier))
        if self.total_timeout is not None:
            object.__setattr__(self, "total_timeout", float(self.total_timeout))

    def validate(self) -> None:
        """Raise ``TypeError``/``ValueError`` unless every field is well formed."""
        base = _check_number("base_delay", self.base_delay)
        if base <= 0:
            raise ValueError("base_delay must be greater than 0")
        maximum = _check_number("max_delay", self.max_delay)
        if maximum < base:
            raise ValueError("max_delay must be greater than or equal to base_delay")
        multiplier = _check_number("multiplier", self.multiplier)
        if multiplier < 1:
            raise ValueError("multiplier must be at least 1")
        attempts = _check_int("max_attempts", self.max_attempts)
        if attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.total_timeout is not None:
            timeout = _check_number("total_timeout", self.total_timeout)
            if timeout <= 0:
                raise ValueError("total_timeout must be greater than 0 or None")
        _check_int("seed", self.seed)


@dataclass(frozen=True)
class BackoffSchedule:
    """The delays computed for one policy, in attempt order.

    ``total_seconds`` is the sum of ``delays`` (``inf`` if that sum exceeds the
    float range).  ``timed_out`` is true when the
    ``total_timeout`` budget shortened or stopped the schedule before
    ``max_attempts`` delays were produced.
    """

    delays: tuple[float, ...]
    total_seconds: float
    timed_out: bool


def compute_schedule(policy: BackoffPolicy) -> BackoffSchedule:
    """Return the deterministic delay schedule described by ``policy``."""
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(
            f"policy must be a BackoffPolicy, not {type(policy).__name__}"
        )
    policy.validate()

    base = float(policy.base_delay)
    maximum = float(policy.max_delay)
    multiplier = float(policy.multiplier)
    budget = None if policy.total_timeout is None else float(policy.total_timeout)

    rng = random.Random(policy.seed)
    delays: list[float] = []
    total = 0.0
    previous = base
    timed_out = False
    for attempt in range(policy.max_attempts):
        if attempt == 0:
            delay = base
        else:
            upper = min(maximum, previous * multiplier)
            delay = base + (upper - base) * rng.random()
            delay = min(max(delay, base), maximum)
        previous = delay

        if budget is not None:
            remaining = budget - total
            if remaining <= 0:
                timed_out = True
                break
            if delay > remaining:
                delay = remaining
                timed_out = True
                delays.append(delay)
                total += delay
                break
        delays.append(delay)
        total += delay

    try:
        total_seconds = math.fsum(delays)
    except OverflowError:  # the true sum exceeds the float range
        total_seconds = math.inf
    return BackoffSchedule(
        delays=tuple(delays),
        total_seconds=total_seconds,
        timed_out=timed_out,
    )


def compute_schedules(policies: Sequence[BackoffPolicy]) -> tuple[BackoffSchedule, ...]:
    """Compute one schedule per policy, returned in input order.

    Every record is checked before any schedule is computed, so a malformed
    record raises ``TypeError`` or ``ValueError`` naming its index.  An empty
    sequence yields an empty tuple.
    """
    if isinstance(policies, str | bytes) or not isinstance(policies, Sequence):
        raise TypeError(
            f"policies must be a sequence, not {type(policies).__name__}"
        )
    for index, policy in enumerate(policies):
        if not isinstance(policy, BackoffPolicy):
            raise TypeError(
                f"policies[{index}] must be a BackoffPolicy, "
                f"not {type(policy).__name__}"
            )
        try:
            policy.validate()
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"policies[{index}]: {exc}") from exc
    return tuple(compute_schedule(policy) for policy in policies)
