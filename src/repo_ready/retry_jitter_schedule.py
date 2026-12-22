"""Compute deterministic exponential backoff schedules with seeded jitter.

Retry ``n`` (counting from 1) has a *ceiling* of
``min(base_delay * multiplier ** (n - 1), max_delay)`` seconds.  The jitter
mode then picks the actual delay:

* ``none``: the ceiling itself,
* ``full``: uniformly between zero and the ceiling,
* ``equal``: uniformly between half the ceiling and the ceiling.

The cap is applied *before* jitter, so no delay ever exceeds ``max_delay``
and capped retries stay spread out instead of bunching at the cap.  Jitter
comes from a private :class:`random.Random` seeded with ``seed``: the same
arguments always give the same schedule, a longer schedule starts with the
shorter one, and the global random state is never touched.  Nothing here
sleeps or reads the clock.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

JITTER_MODES = ("none", "full", "equal")
MAX_RETRIES = 10_000
MAX_SECONDS = 1e12


@dataclass(frozen=True)
class RetryDelay:
    """One retry: its 1-based number, capped ceiling and jittered delay."""

    retry: int
    ceiling: float
    delay: float

    def to_dict(self) -> dict[str, object]:
        return {"retry": self.retry, "ceiling": self.ceiling, "delay": self.delay}


@dataclass(frozen=True)
class RetrySchedule:
    """A computed backoff schedule and the parameters that produced it."""

    base_delay: float
    multiplier: float
    max_delay: float
    jitter: str
    seed: int
    delays: tuple[RetryDelay, ...]

    @property
    def total_delay(self) -> float:
        """Seconds spent waiting if every retry is used."""
        return math.fsum(item.delay for item in self.delays)

    def to_dict(self) -> dict[str, object]:
        return {
            "base_delay": self.base_delay,
            "multiplier": self.multiplier,
            "max_delay": self.max_delay,
            "jitter": self.jitter,
            "seed": self.seed,
            "total_delay": self.total_delay,
            "delays": [item.to_dict() for item in self.delays],
        }


def compute_retry_schedule(
    *,
    retries: int,
    base_delay: float,
    max_delay: float,
    multiplier: float = 2.0,
    jitter: str = "full",
    seed: int = 0,
) -> RetrySchedule:
    """Return the backoff schedule for ``retries`` retries, delays in seconds.

    ``retries`` excludes the initial attempt; zero gives an empty schedule.
    A ``base_delay`` above ``max_delay`` is clamped to the cap.

    Raises ``TypeError`` for arguments of the wrong type (``bool`` is not
    accepted as a number) and ``ValueError`` for an unknown ``jitter`` mode,
    ``retries`` outside ``0..MAX_RETRIES``, a negative ``seed``, a delay
    outside ``0..MAX_SECONDS``, or a ``multiplier`` that is below 1 or not
    finite.
    """
    _check_int(retries, "retries")
    if retries > MAX_RETRIES:
        raise ValueError(f"retries must be at most {MAX_RETRIES}")
    # Random() ignores the sign of an integer seed, so negative seeds would
    # silently repeat the schedule of their positive counterparts.
    _check_int(seed, "seed")
    base = _seconds(base_delay, "base_delay")
    cap = _seconds(max_delay, "max_delay")
    factor = _number(multiplier, "multiplier")
    if factor < 1:
        raise ValueError("multiplier must be at least 1")
    if not isinstance(jitter, str):
        raise TypeError("jitter must be a string")
    if jitter not in JITTER_MODES:
        raise ValueError(f"jitter must be one of: {', '.join(JITTER_MODES)}")

    rng = random.Random(seed)
    delays: list[RetryDelay] = []
    ceiling = min(base, cap)
    for retry in range(1, retries + 1):
        delays.append(RetryDelay(retry, ceiling, _apply_jitter(ceiling, jitter, rng)))
        # Growing from the capped value cannot overflow the way
        # ``factor ** retry`` would for long schedules.
        ceiling = min(ceiling * factor, cap)
    return RetrySchedule(base, factor, cap, jitter, seed, tuple(delays))


def _apply_jitter(ceiling: float, jitter: str, rng: random.Random) -> float:
    if jitter == "none":
        return ceiling
    floor = ceiling / 2 if jitter == "equal" else 0.0
    return floor + (ceiling - floor) * rng.random()


def _check_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _seconds(value: object, name: str) -> float:
    result = _number(value, name)
    if not 0 <= result <= MAX_SECONDS:
        raise ValueError(f"{name} must be between 0 and {MAX_SECONDS:g} seconds")
    return result
