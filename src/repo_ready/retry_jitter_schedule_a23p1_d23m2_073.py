"""Deterministic exponential backoff schedules with seeded jitter and max-delay caps."""

from __future__ import annotations

import math
import random
from typing import List


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_finite(name: str, value: object) -> float:
    if not _is_number(value):
        raise TypeError(f"{name} must be a number")
    result = float(value)  # type: ignore[arg-type]
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def backoff_schedule(
    attempts: int,
    base_delay: float,
    max_delay: float,
    *,
    factor: float = 2.0,
    jitter: float = 0.0,
    seed: int = 0,
) -> List[float]:
    """Return ``attempts`` delays.

    Delay ``i`` is ``min(base_delay * factor**i, max_delay)`` reduced by a
    seeded random fraction of up to ``jitter`` (0..1). Results never exceed
    ``max_delay`` and are identical for identical inputs.
    """
    if isinstance(attempts, bool) or not isinstance(attempts, int):
        raise TypeError("attempts must be an int")
    if attempts < 0:
        raise ValueError("attempts must be >= 0")
    base = _require_finite("base_delay", base_delay)
    cap = _require_finite("max_delay", max_delay)
    fac = _require_finite("factor", factor)
    jit = _require_finite("jitter", jitter)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    if base <= 0:
        raise ValueError("base_delay must be > 0")
    if cap <= 0:
        raise ValueError("max_delay must be > 0")
    if cap < base:
        raise ValueError("max_delay must be >= base_delay")
    if fac < 1:
        raise ValueError("factor must be >= 1")
    if not 0.0 <= jit <= 1.0:
        raise ValueError("jitter must be between 0 and 1")

    rng = random.Random(seed)
    delays: List[float] = []
    raw = base
    for _ in range(attempts):
        capped = min(raw, cap)
        delay = capped * (1.0 - jit * rng.random())
        delays.append(min(delay, cap))
        raw = min(raw * fac, cap)  # keep growth bounded; avoids overflow
    return delays


def total_delay(
    attempts: int,
    base_delay: float,
    max_delay: float,
    *,
    factor: float = 2.0,
    jitter: float = 0.0,
    seed: int = 0,
) -> float:
    """Return the sum of the schedule's delays."""
    return sum(
        backoff_schedule(
            attempts, base_delay, max_delay, factor=factor, jitter=jitter, seed=seed
        )
    )
