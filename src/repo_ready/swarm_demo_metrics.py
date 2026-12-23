"""Parallel speedup metrics for swarm demo runs.

:func:`compute_speedup` takes the durations of the individual steps of a
parallel run and the measured wall-clock time of the whole run.  It reports

* ``sum_step_s``: the total time spent across all steps (the serial time),
* ``wall_s``: the wall-clock time as given,
* ``speedup``: ``sum_step_s / wall_s`` rounded to two decimals, or ``0.0``
  when ``wall_s`` is zero, and
* ``efficiency``: ``speedup / number of steps``, or ``0.0`` for no steps.

Negative or non-finite values raise ``ValueError``; non-numeric values and
non-iterable step collections raise ``TypeError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def _check_duration(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def compute_speedup(step_durations: list[float], wall_time: float) -> dict[str, float]:
    """Return serial-sum, wall-clock, speedup and efficiency for a parallel run.

    ``step_durations`` may be empty, which gives a serial sum of ``0.0``.
    Raises ``ValueError`` if any duration or ``wall_time`` is negative or
    non-finite, and ``TypeError`` if a value is not a real number.
    """
    if isinstance(step_durations, (str, bytes)) or not isinstance(step_durations, Iterable):
        raise TypeError("step_durations must be an iterable of numbers")
    durations = [_check_duration(d, "step duration") for d in step_durations]
    wall = _check_duration(wall_time, "wall_time")

    sum_step = math.fsum(durations)
    speedup = round(sum_step / wall, 2) if wall > 0 else 0.0
    efficiency = speedup / len(durations) if durations else 0.0
    return {
        "sum_step_s": sum_step,
        "wall_s": wall,
        "speedup": speedup,
        "efficiency": efficiency,
    }
