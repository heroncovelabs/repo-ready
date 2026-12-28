"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``backoff_jitter`` turns a validated ``BackoffPolicy`` into a
``BackoffSchedule``: the sleep delays to use between successive attempts.

Each delay is drawn from a ``random.Random`` seeded by the policy, so the same
policy always yields the same schedule.  The draw follows "decorrelated
jitter": delay ``n`` is uniform in ``[base, min(cap, growth * delay[n-1])]``
(with ``delay[-1] == base``), which makes the upper bound grow exponentially
with the previous delay while never exceeding ``cap``.

``total_timeout`` caps the sum of all delays.  Delays are emitted in attempt
order; the first delay that would push the running total past the cap ends the
schedule and sets ``truncated``.

Invalid arguments raise ``TypeError`` (wrong type, including ``bool`` for a
number) or ``ValueError`` (right type, out-of-range or non-finite value).
Only the standard library is used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = ["BackoffPolicy", "BackoffSchedule", "backoff_jitter"]

_MAX_ATTEMPTS_LIMIT = 1_000_000


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(name: str, value: object) -> int:
    """Return ``value`` if it is a plain int (bools are rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters for one backoff schedule.

    - ``base_delay``: first delay and lower bound of every delay, seconds, > 0.
    - ``max_delay``: upper bound of every delay, seconds, >= ``base_delay``.
    - ``max_attempts``: total attempts, >= 1; the schedule has
      ``max_attempts - 1`` delays, one before each retry.
    - ``seed``: int seeding the jitter; the same seed gives the same schedule.
    - ``growth``: factor applied to the previous delay to form the jitter
      upper bound, >= 1.  Defaults to 3.0.
    - ``total_timeout``: cap on the sum of all delays, seconds, > 0, or
      ``None`` for no cap.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    seed: int
    growth: float = 3.0
    total_timeout: float | None = None

    def __post_init__(self) -> None:
        base = _check_real("base_delay", self.base_delay)
        cap = _check_real("max_delay", self.max_delay)
        growth = _check_real("growth", self.growth)
        attempts = _check_int("max_attempts", self.max_attempts)
        seed = _check_int("seed", self.seed)
        if base <= 0:
            raise ValueError("base_delay must be greater than 0")
        if cap < base:
            raise ValueError("max_delay must be greater than or equal to base_delay")
        if growth < 1:
            raise ValueError("growth must be at least 1")
        if not 1 <= attempts <= _MAX_ATTEMPTS_LIMIT:
            raise ValueError(
                f"max_attempts must be between 1 and {_MAX_ATTEMPTS_LIMIT}"
            )
        if self.total_timeout is not None:
            timeout = _check_real("total_timeout", self.total_timeout)
            if timeout <= 0:
                raise ValueError("total_timeout must be greater than 0 when given")
        # Normalise numeric fields to float so equal policies compare equal.
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "growth", growth)
        object.__setattr__(self, "max_attempts", attempts)
        object.__setattr__(self, "seed", seed)
        if self.total_timeout is not None:
            object.__setattr__(self, "total_timeout", timeout)


@dataclass(frozen=True)
class BackoffSchedule:
    """Result of ``backoff_jitter``.

    ``delays`` holds the sleep before each retry, in attempt order.
    ``total`` is ``sum(delays)``.  ``truncated`` is true when the total timeout
    stopped the schedule before ``max_attempts - 1`` delays were produced.
    """

    delays: tuple[float, ...]
    total: float
    truncated: bool


def backoff_jitter(policy: BackoffPolicy) -> BackoffSchedule:
    """Compute the deterministic jittered delay schedule for ``policy``.

    Raises ``TypeError`` if ``policy`` is not a ``BackoffPolicy``.
    """
    if not isinstance(policy, BackoffPolicy):
        raise TypeError(
            f"policy must be a BackoffPolicy, not {type(policy).__name__}"
        )
    rng = random.Random(policy.seed)
    delays: list[float] = []
    total = 0.0
    truncated = False
    previous = policy.base_delay
    for _ in range(policy.max_attempts - 1):
        upper = min(policy.max_delay, previous * policy.growth)
        delay = min(policy.max_delay, rng.uniform(policy.base_delay, upper))
        if policy.total_timeout is not None and total + delay > policy.total_timeout:
            truncated = True
            break
        delays.append(delay)
        total += delay
        previous = delay
    return BackoffSchedule(delays=tuple(delays), total=total, truncated=truncated)
