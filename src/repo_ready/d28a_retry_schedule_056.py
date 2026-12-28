"""Deterministic capped exponential backoff schedules with jitter bounds.

``build_retry_schedule`` computes the delay before each retry as::

    nominal_i = min(base_delay_s * multiplier ** (i - 1), max_delay_s)

and reports the jitter envelope around every nominal delay.  With a jitter
ratio ``j`` the real delay for retry ``i`` is guaranteed to lie in
``[nominal_i * (1 - j), min(nominal_i * (1 + j), max_delay_s)]``.  The
schedule itself is pure data: no clocks, randomness, I/O or sleeping happens
here, so the same inputs always produce the same output.

``RetrySchedule.fits_budget`` checks the worst-case cumulative wall-clock time
of all retry delays against a total budget in seconds.

Invalid arguments raise ``TypeError`` (wrong type, including ``bool``) or
``ValueError`` (out-of-range or non-finite numbers).  Error messages name the
offending parameter and never echo the supplied value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "RetryAttempt",
    "RetrySchedule",
    "build_retry_schedule",
]


@dataclass(frozen=True)
class RetryAttempt:
    """One retry delay together with its jitter envelope.

    ``index`` is 1-based: retry 1 is the wait before the second attempt.
    ``cumulative_min_s`` and ``cumulative_max_s`` are the running totals of the
    lower and upper bounds up to and including this retry.
    """

    index: int
    nominal_s: float
    min_s: float
    max_s: float
    cumulative_min_s: float
    cumulative_max_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """An ordered, immutable sequence of retry delays."""

    attempts: tuple[RetryAttempt, ...]

    @property
    def retries(self) -> int:
        """Number of retry delays in the schedule."""
        return len(self.attempts)

    @property
    def worst_case_total_s(self) -> float:
        """Upper bound on the total time spent waiting between attempts."""
        if not self.attempts:
            return 0.0
        return self.attempts[-1].cumulative_max_s

    @property
    def best_case_total_s(self) -> float:
        """Lower bound on the total time spent waiting between attempts."""
        if not self.attempts:
            return 0.0
        return self.attempts[-1].cumulative_min_s

    def fits_budget(self, budget_s: float) -> bool:
        """Return True if even the worst-case total wait is within ``budget_s``.

        ``math.inf`` means no budget limit.
        """
        budget = _non_negative_real("budget_s", budget_s, allow_inf=True)
        return self.worst_case_total_s <= budget


def build_retry_schedule(
    *,
    base_delay_s: float,
    max_retries: int,
    multiplier: float = 2.0,
    max_delay_s: float = math.inf,
    jitter_ratio: float = 0.0,
) -> RetrySchedule:
    """Build a capped exponential backoff schedule with jitter bounds.

    Args:
        base_delay_s: Delay before the first retry, in seconds (``>= 0``).
        max_retries: Number of retry delays to produce (``>= 0``). Zero yields
            an empty schedule.
        multiplier: Growth factor between consecutive delays (``>= 1``).
        max_delay_s: Cap applied to every delay, in seconds (``>= 0``).
            Defaults to no cap.
        jitter_ratio: Relative jitter half-width in ``[0, 1]``. Zero means the
            envelope collapses onto the nominal delay.

    Raises:
        TypeError: If an argument has the wrong type (``bool`` is rejected).
        ValueError: If an argument is non-finite or out of range.
    """
    base = _non_negative_real("base_delay_s", base_delay_s)
    retries = _non_negative_int("max_retries", max_retries)
    growth = _real("multiplier", multiplier)
    if not math.isfinite(growth) or growth < 1.0:
        raise ValueError("multiplier must be a finite number >= 1")
    cap = _non_negative_real("max_delay_s", max_delay_s, allow_inf=True)
    jitter = _real("jitter_ratio", jitter_ratio)
    if not math.isfinite(jitter) or not 0.0 <= jitter <= 1.0:
        raise ValueError("jitter_ratio must be a finite number in [0, 1]")

    attempts: list[RetryAttempt] = []
    cumulative_min = 0.0
    cumulative_max = 0.0
    current = min(base, cap)
    for index in range(1, retries + 1):
        nominal = min(current, cap)
        low = nominal * (1.0 - jitter)
        high = min(nominal * (1.0 + jitter), cap)
        cumulative_min += low
        cumulative_max += high
        attempts.append(
            RetryAttempt(
                index=index,
                nominal_s=nominal,
                min_s=low,
                max_s=high,
                cumulative_min_s=cumulative_min,
                cumulative_max_s=cumulative_max,
            )
        )
        current = min(nominal * growth, cap)
    return RetrySchedule(attempts=tuple(attempts))


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    return float(value)


def _non_negative_real(name: str, value: object, *, allow_inf: bool = False) -> float:
    number = _real(name, value)
    if math.isnan(number) or (not allow_inf and math.isinf(number)):
        raise ValueError(f"{name} must be a finite number")
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value
