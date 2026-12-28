"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Pure standard library.  :func:`backoff_jitter` turns a :class:`BackoffPolicy`
into a :class:`BackoffSchedule`: an ordered tuple of sleep delays in seconds.

Each delay is drawn from ``[base_delay, min(max_delay, previous * multiplier)]``
using a :class:`random.Random` seeded with ``policy.seed``, so the same policy
always yields the same schedule.  The first draw uses ``base_delay`` as the
previous value.  When ``total_timeout`` is set, delays are cut short so their
sum never exceeds it; the cut-off delay is the last one and ``truncated`` is
set.  Zero attempts or a zero timeout yield an empty schedule.

Invalid arguments raise :class:`BackoffError`, a subclass of ``ValueError``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = [
    "MAX_ATTEMPTS",
    "BackoffError",
    "BackoffPolicy",
    "BackoffSchedule",
    "backoff_jitter",
]

MAX_ATTEMPTS = 100_000
_FIT_TOLERANCE = 1e-9  # seconds; absorbs float rounding in the running sum


class BackoffError(ValueError):
    """Raised when a backoff policy holds a wrong type or an invalid value."""


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters of a backoff schedule.

    - ``base_delay``: first and minimum delay in seconds, finite and > 0.
    - ``max_delay``: upper bound for every delay, finite and >= ``base_delay``.
    - ``multiplier``: growth factor of the jitter window, finite and >= 1.
    - ``max_attempts``: number of delays, an int in ``0..MAX_ATTEMPTS``.
    - ``total_timeout``: cap on the sum of all delays, finite and >= 0, or
      ``None`` for no cap.
    - ``seed``: int seed for the jitter generator (bools are rejected).
    """

    base_delay: float
    max_delay: float
    multiplier: float = 3.0
    max_attempts: int = 5
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_real("base_delay", self.base_delay)
        cap = _check_real("max_delay", self.max_delay)
        mult = _check_real("multiplier", self.multiplier)
        timeout = self.total_timeout
        if timeout is not None:
            timeout = _check_real("total_timeout", timeout)
        attempts = self.max_attempts
        if isinstance(attempts, bool) or not isinstance(attempts, int):
            raise BackoffError("max_attempts must be an int")
        if not 0 <= attempts <= MAX_ATTEMPTS:
            raise BackoffError(f"max_attempts must be between 0 and {MAX_ATTEMPTS}")
        seed = self.seed
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise BackoffError("seed must be an int")
        if base <= 0:
            raise BackoffError("base_delay must be greater than 0")
        if cap < base:
            raise BackoffError("max_delay must be greater than or equal to base_delay")
        if mult < 1:
            raise BackoffError("multiplier must be at least 1")
        if timeout is not None and timeout < 0:
            raise BackoffError("total_timeout must be greater than or equal to 0")
        # Normalise to floats so the policy holds exactly what was validated.
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "multiplier", mult)
        object.__setattr__(self, "total_timeout", timeout)
        object.__setattr__(self, "max_attempts", attempts)
        object.__setattr__(self, "seed", seed)


@dataclass(frozen=True)
class BackoffSchedule:
    """Ordered sleep delays produced by :func:`backoff_jitter`.

    - ``delays``: the delays in seconds, in attempt order.
    - ``total``: the sum of ``delays``, computed with :func:`math.fsum`.
    - ``truncated``: True when ``total_timeout`` cut the schedule short.
    """

    delays: tuple[float, ...]
    total: float
    truncated: bool


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise BackoffError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise BackoffError(f"{name} must be finite")
    return number


def backoff_jitter(policy: BackoffPolicy) -> BackoffSchedule:
    """Compute the deterministic, timeout-capped jittered schedule for ``policy``.

    Raises :class:`BackoffError` if ``policy`` is not a :class:`BackoffPolicy`.
    """
    if not isinstance(policy, BackoffPolicy):
        raise BackoffError("policy must be a BackoffPolicy")
    # Re-validate in case the frozen fields were replaced via object.__setattr__.
    policy.__post_init__()

    rng = random.Random(policy.seed)
    delays: list[float] = []
    truncated = False
    elapsed = 0.0
    previous = policy.base_delay
    for _ in range(policy.max_attempts):
        upper = min(policy.max_delay, previous * policy.multiplier)
        delay = rng.uniform(policy.base_delay, upper)
        delay = min(max(delay, policy.base_delay), policy.max_delay)
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if remaining <= _FIT_TOLERANCE:
                truncated = True
                break
            if delay > remaining + _FIT_TOLERANCE:
                delays.append(max(remaining, 0.0))
                truncated = True
                break
        delays.append(delay)
        elapsed += delay
        previous = delay

    total = math.fsum(delays)
    return BackoffSchedule(delays=tuple(delays), total=total, truncated=truncated)
