"""Deterministic exponential backoff schedules with seeded jitter.

``backoff_schedule`` returns the delays to wait before each retry. The delay
for retry ``i`` (counting from zero) starts from the exponential value
``min(max_delay, base_delay * multiplier ** i)``, to which a jitter mode is
then applied:

- ``none``: the exponential value itself;
- ``full``: a pseudo-random value between zero and the exponential value;
- ``equal``: half the exponential value plus a pseudo-random value between
  zero and the other half.

The cap is applied before jitter and jitter never increases a delay, so no
delay exceeds ``max_delay``. Randomness comes from a private
``random.Random(seed)``, so equal arguments always give equal schedules, the
module-level random state is left alone, and a longer schedule extends a
shorter one. Nothing here sleeps or reads the clock.
"""

from __future__ import annotations

import math
import random

JITTER_NONE = "none"
JITTER_FULL = "full"
JITTER_EQUAL = "equal"
JITTER_MODES = (JITTER_NONE, JITTER_FULL, JITTER_EQUAL)


def backoff_schedule(
    retries: int,
    *,
    base_delay: float,
    max_delay: float,
    multiplier: float = 2.0,
    jitter: str = JITTER_FULL,
    seed: int = 0,
) -> tuple[float, ...]:
    """Return ``retries`` delays, in the units of ``base_delay``.

    ``retries`` and ``seed`` must be non-negative integers, ``base_delay`` and
    ``max_delay`` finite non-negative numbers, ``multiplier`` a finite number
    of at least 1 and ``jitter`` one of :data:`JITTER_MODES`. A wrong type
    raises ``TypeError`` (``bool`` is not accepted as a number) and a value
    out of range raises ``ValueError``. A ``base_delay`` above ``max_delay``
    is capped like any other delay.
    """
    _check_count("retries", retries)
    # Negative seeds are rejected because random.Random treats -n like n.
    _check_count("seed", seed)
    base = _check_number("base_delay", base_delay, minimum=0.0)
    cap = _check_number("max_delay", max_delay, minimum=0.0)
    factor = _check_number("multiplier", multiplier, minimum=1.0)
    if not isinstance(jitter, str):
        raise TypeError(f"jitter must be str, not {type(jitter).__name__}")
    if jitter not in JITTER_MODES:
        raise ValueError(f"jitter must be one of {', '.join(JITTER_MODES)}")

    rng = random.Random(seed)
    delays: list[float] = []
    # Grow step by step: ``factor ** i`` raises OverflowError for large ``i``.
    exponential = min(base, cap)
    for _ in range(retries):
        if jitter == JITTER_NONE:
            delay = exponential
        elif jitter == JITTER_FULL:
            delay = exponential * rng.random()
        else:
            half = exponential / 2
            delay = half + half * rng.random()
        delays.append(delay)
        exponential = min(exponential * factor, cap)
    return tuple(delays)


def _check_count(name: str, value: int) -> None:
    """Require a non-negative, non-``bool`` integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _check_number(name: str, value: float, *, minimum: float) -> float:
    """Return ``value`` as a finite float no smaller than ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number) or number < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum:g}")
    return number
