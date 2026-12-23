"""Deterministic exponential backoff schedules with seeded jitter and max caps.

A schedule is a pure function of its parameters: the same ``(attempts,
base_delay, factor, max_delay, jitter, seed)`` always yields the same delays.
Jitter is drawn from a private ``random.Random(seed)`` instance, so the global
random state is never touched. Every delay is capped at ``max_delay``, both
before and after jitter is applied.

Jitter modes:

* ``"none"``  - the capped exponential delay, unmodified.
* ``"full"``  - uniform in ``[0, nominal]``.
* ``"equal"`` - uniform in ``[nominal / 2, nominal]``.

Only the standard library is used.
"""

from __future__ import annotations

import math
import random
from typing import Final

JITTER_MODES: Final[frozenset[str]] = frozenset({"none", "full", "equal"})


def _require_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_int(name: str, value: object) -> int:
    """Return ``value`` as an int, rejecting bools and non-integers."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _validate(
    base_delay: float, factor: float, max_delay: float, jitter: str
) -> None:
    if base_delay <= 0:
        raise ValueError(f"base_delay must be positive, got {base_delay!r}")
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor!r}")
    if max_delay <= 0:
        raise ValueError(f"max_delay must be positive, got {max_delay!r}")
    if base_delay > max_delay:
        raise ValueError(
            f"base_delay ({base_delay!r}) must not exceed max_delay ({max_delay!r})"
        )
    if jitter not in JITTER_MODES:
        raise ValueError(
            f"jitter must be one of {sorted(JITTER_MODES)}, got {jitter!r}"
        )


def backoff_schedule(
    attempts: int,
    *,
    base_delay: float,
    max_delay: float,
    factor: float = 2.0,
    jitter: str = "none",
    seed: int = 0,
) -> tuple[float, ...]:
    """Return ``attempts`` retry delays in seconds, each at most ``max_delay``.

    The nominal delay for retry ``n`` (zero-based) is
    ``min(base_delay * factor**n, max_delay)``, computed iteratively so large
    attempt numbers cannot overflow. ``jitter`` then selects a value within the
    nominal delay as described in the module docstring.

    Raises ``TypeError`` for wrongly typed arguments and ``ValueError`` for
    out-of-range or non-finite values, unknown jitter modes, or a negative
    ``attempts``.
    """
    count = _require_int("attempts", attempts)
    if count < 0:
        raise ValueError(f"attempts must be non-negative, got {attempts!r}")
    base = _require_real("base_delay", base_delay)
    cap = _require_real("max_delay", max_delay)
    grow = _require_real("factor", factor)
    seed_value = _require_int("seed", seed)
    if not isinstance(jitter, str):
        raise TypeError(f"jitter must be a string, got {type(jitter).__name__}")
    _validate(base, grow, cap, jitter)

    rng = random.Random(seed_value)
    delays: list[float] = []
    nominal = base
    for index in range(count):
        if index > 0:
            nominal = min(nominal * grow, cap)
        if jitter == "none":
            delay = nominal
        elif jitter == "full":
            delay = rng.uniform(0.0, nominal)
        else:
            delay = nominal / 2.0 + rng.uniform(0.0, nominal / 2.0)
        delays.append(min(delay, cap))
    return tuple(delays)


def total_delay(schedule: tuple[float, ...] | list[float]) -> float:
    """Return the sum of a schedule's delays in seconds."""
    return float(math.fsum(schedule))
