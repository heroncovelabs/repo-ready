"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant d28c-032. Stdlib only.

The schedule follows the "decorrelated jitter" scheme: each delay is drawn
uniformly from ``[base_delay, 3 * previous_delay]`` and clamped to
``max_delay``. A fixed ``seed`` makes the whole schedule reproducible. An
optional ``total_timeout`` caps the sum of all delays; the delay that would
cross the cap is shortened to the remaining budget and the schedule ends.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = ["BackoffJitterError", "BackoffPolicy", "backoff_jitter"]


class BackoffJitterError(ValueError):
    """Raised when a backoff policy or its inputs are invalid."""


def _check_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffJitterError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise BackoffJitterError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise BackoffJitterError(f"{name} must be finite, got {value!r}")
    return number


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffJitterError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise BackoffJitterError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters for a backoff schedule.

    * ``base_delay``: first delay and lower bound of every jittered delay (> 0 seconds).
    * ``max_delay``: upper bound for any single delay (>= ``base_delay``).
    * ``max_attempts``: total attempts including the first; the schedule holds
      ``max_attempts - 1`` delays (>= 1, so 1 means no retries).
    * ``total_timeout``: optional cap on the sum of all delays (> 0 seconds), or ``None``.
    * ``seed``: integer seed for the jitter generator (default 0).
    """

    base_delay: float = 0.1
    max_delay: float = 30.0
    max_attempts: int = 5
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_real("base_delay", self.base_delay)
        cap = _check_real("max_delay", self.max_delay)
        if base <= 0:
            raise BackoffJitterError(f"base_delay must be > 0, got {self.base_delay!r}")
        if cap < base:
            raise BackoffJitterError(
                f"max_delay ({self.max_delay!r}) must be >= base_delay ({self.base_delay!r})"
            )
        _check_int("max_attempts", self.max_attempts, 1)
        if self.total_timeout is not None:
            total = _check_real("total_timeout", self.total_timeout)
            if total <= 0:
                raise BackoffJitterError(f"total_timeout must be > 0, got {self.total_timeout!r}")
        seed = _check_int("seed", self.seed, -(2**63))
        if seed > 2**63 - 1:
            raise BackoffJitterError(f"seed must fit in 64 signed bits, got {seed}")


def backoff_jitter(policy: BackoffPolicy) -> tuple[float, ...]:
    """Return the deterministic sequence of delays (seconds) for ``policy``.

    The result has at most ``policy.max_attempts - 1`` entries. Every delay lies
    in ``[base_delay, max_delay]``, and their sum never exceeds
    ``total_timeout`` when one is set. The same policy always yields the same
    tuple.
    """
    if not isinstance(policy, BackoffPolicy):
        raise BackoffJitterError(f"policy must be a BackoffPolicy, got {type(policy).__name__}")
    # Re-validate: the dataclass is frozen but fields may hold values set via object.__setattr__.
    policy.__post_init__()

    base = float(policy.base_delay)
    cap = float(policy.max_delay)
    budget = None if policy.total_timeout is None else float(policy.total_timeout)
    rng = random.Random(policy.seed)

    delays: list[float] = []
    previous = base
    spent = 0.0
    for _ in range(policy.max_attempts - 1):
        drawn = min(cap, rng.uniform(base, previous * 3))
        previous = drawn
        if budget is not None:
            remaining = budget - spent
            if remaining <= 0:
                break
            drawn = min(drawn, remaining)
        delays.append(drawn)
        spent += drawn
        if budget is not None and spent >= budget:
            break
    return tuple(delays)
