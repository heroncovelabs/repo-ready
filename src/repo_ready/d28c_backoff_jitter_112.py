"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Inputs
------
:class:`BackoffPolicy` describes one retry schedule:

``base_delay``
    Finite number of seconds, ``> 0``.  Lower bound of every delay.
``max_delay``
    Finite number of seconds, ``>= base_delay``.  Upper bound of every delay.
``multiplier``
    Finite number, ``>= 1``.  Growth factor applied to the previous delay
    when computing the jitter window.
``max_attempts``
    Integer, ``1 <= max_attempts <= MAX_ATTEMPTS_LIMIT``.  Total number of
    attempts, so the schedule holds at most ``max_attempts - 1`` delays.
``total_timeout``
    ``None`` (no total cap) or a finite number, ``> 0``.  Upper bound on the
    sum of all delays in the schedule.
``seed``
    Integer, ``>= 0``.  Seeds the pseudo-random generator; the same policy
    always yields the same schedule.

Model
-----
Decorrelated jitter (the previous delay drives the next window, not the
attempt number)::

    delay_1 = base_delay
    delay_n = min(max_delay, uniform(base_delay, delay_{n-1} * multiplier))

Every delay lies in ``[base_delay, max_delay]``.  Scheduling stops early, before the attempt that would push the
cumulative delay past ``total_timeout``, so the sum of delays never exceeds
the cap.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

__all__ = [
    "MAX_ATTEMPTS_LIMIT",
    "BackoffDelay",
    "BackoffError",
    "BackoffPolicy",
    "compute_schedule",
    "policy_from_mapping",
]

MAX_ATTEMPTS_LIMIT: Final[int] = 10_000
_POLICY_FIELDS: Final[frozenset[str]] = frozenset(
    {"base_delay", "max_delay", "multiplier", "max_attempts", "total_timeout", "seed"}
)


class BackoffError(ValueError):
    """Raised when a backoff policy or record holds an invalid value."""


@dataclass(frozen=True)
class BackoffDelay:
    """One scheduled delay: its 1-based retry index, length and running total."""

    retry: int
    delay: float
    cumulative: float


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters of a bounded, seeded, decorrelated-jitter backoff."""

    base_delay: float
    max_delay: float
    multiplier: float = 3.0
    max_attempts: int = 5
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _finite_number("base_delay", self.base_delay)
        cap = _finite_number("max_delay", self.max_delay)
        mult = _finite_number("multiplier", self.multiplier)
        attempts = _integer("max_attempts", self.max_attempts)
        seed = _integer("seed", self.seed)

        if base <= 0:
            raise BackoffError(f"base_delay must be > 0, got {base!r}")
        if cap < base:
            raise BackoffError(f"max_delay ({cap!r}) must be >= base_delay ({base!r})")
        if mult < 1:
            raise BackoffError(f"multiplier must be >= 1, got {mult!r}")
        if not 1 <= attempts <= MAX_ATTEMPTS_LIMIT:
            raise BackoffError(
                f"max_attempts must be in [1, {MAX_ATTEMPTS_LIMIT}], got {attempts!r}"
            )
        if seed < 0:
            raise BackoffError(f"seed must be >= 0, got {seed!r}")

        timeout: float | None = None
        if self.total_timeout is not None:
            timeout = _finite_number("total_timeout", self.total_timeout)
            if timeout <= 0:
                raise BackoffError(f"total_timeout must be > 0, got {timeout!r}")

        # Normalise to canonical types so equal policies compare equal.
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "multiplier", mult)
        object.__setattr__(self, "max_attempts", attempts)
        object.__setattr__(self, "total_timeout", timeout)
        object.__setattr__(self, "seed", seed)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(name: str, value: object) -> float:
    """Return ``value`` as a finite float, or raise a documented error."""
    if not _is_number(value):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise BackoffError(f"{name} is too large to represent: {value!r}") from exc
    if not math.isfinite(number):
        raise BackoffError(f"{name} must be finite, got {value!r}")
    return number


def _integer(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def policy_from_mapping(data: object) -> BackoffPolicy:
    """Build a :class:`BackoffPolicy` from a mapping, rejecting malformed records.

    ``base_delay`` and ``max_delay`` are required.  Unknown keys, non-string
    keys and non-mapping inputs are errors.  Missing optional keys take the
    dataclass defaults.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"policy record must be a mapping, got {type(data).__name__}")
    for key in data:
        if not isinstance(key, str):
            raise BackoffError(f"policy keys must be strings, got {key!r}")
        if key not in _POLICY_FIELDS:
            raise BackoffError(f"unknown policy key: {key!r}")
    for required in ("base_delay", "max_delay"):
        if required not in data:
            raise BackoffError(f"policy record is missing {required!r}")
    return BackoffPolicy(**dict(data))


def compute_schedule(policy: BackoffPolicy) -> tuple[BackoffDelay, ...]:
    """Return the retry delays for ``policy`` in retry order.

    The result is empty when ``max_attempts`` is 1.  The same policy always
    returns the same tuple.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(f"policy must be a BackoffPolicy, got {type(policy).__name__}")

    rng = random.Random(policy.seed)
    budget = policy.total_timeout
    schedule: list[BackoffDelay] = []
    previous = policy.base_delay
    total = 0.0

    for retry in range(1, policy.max_attempts):
        upper = min(policy.max_delay, previous * policy.multiplier)
        raw = rng.uniform(policy.base_delay, upper) if upper > policy.base_delay else upper
        delay = min(policy.max_delay, max(policy.base_delay, raw))
        if budget is not None and total + delay > budget:
            break
        total = total + delay
        schedule.append(BackoffDelay(retry=retry, delay=delay, cumulative=total))
        previous = delay

    return tuple(schedule)
