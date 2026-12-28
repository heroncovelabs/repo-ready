"""Deterministic capped exponential backoff schedules with jitter and budgets.

A :class:`RetryPolicy` describes how retries are spaced::

    nominal(k) = min(max_delay_s, base_delay_s * multiplier ** (k - 1))   for k >= 1

Each retry delay is jittered inside a symmetric band around the nominal
value, ``[nominal * (1 - jitter_ratio), nominal * (1 + jitter_ratio)]``, and is
then clamped to ``[0, max_delay_s]``.  Jitter fractions are either supplied by
the caller (one value in ``[0, 1]`` per retry) or derived from ``seed`` with
:mod:`random`, so the same inputs always produce the same schedule.

:func:`build_schedule` stops early when the cumulative wall-clock time of the
delays would exceed ``budget_s``.  The module is stdlib-only and has no side
effects: it never reads the clock, the environment or the filesystem.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = [
    "RetryPolicy",
    "ScheduledRetry",
    "RetryScheduleError",
    "Schedule",
    "nominal_delay",
    "jitter_bounds",
    "jitter_delay",
    "build_schedule",
    "within_budget",
]


class RetryScheduleError(ValueError):
    """Raised when a policy or schedule input is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Immutable backoff policy.

    * ``max_retries``: number of retries after the first attempt (``>= 0``).
    * ``base_delay_s``: delay before the first retry, finite and ``>= 0``.
    * ``multiplier``: growth factor per retry, finite and ``>= 1``.
    * ``max_delay_s``: cap on any single delay, finite and ``>= base_delay_s``.
    * ``jitter_ratio``: half-width of the jitter band as a fraction of the
      nominal delay, finite and within ``[0, 1]``.
    * ``budget_s``: total wall-clock budget for all delays, finite and
      ``>= 0``, or ``None`` for no budget.
    """

    max_retries: int
    base_delay_s: float
    multiplier: float = 2.0
    max_delay_s: float = 60.0
    jitter_ratio: float = 0.0
    budget_s: Optional[float] = None

    def __post_init__(self) -> None:
        _check_int(self.max_retries, "max_retries", minimum=0)
        _check_real(self.base_delay_s, "base_delay_s", minimum=0.0)
        _check_real(self.multiplier, "multiplier", minimum=1.0)
        _check_real(self.max_delay_s, "max_delay_s", minimum=0.0)
        _check_real(self.jitter_ratio, "jitter_ratio", minimum=0.0, maximum=1.0)
        if self.base_delay_s > self.max_delay_s:
            raise RetryScheduleError(
                "base_delay_s must not exceed max_delay_s "
                f"(got base_delay_s={self.base_delay_s!r}, max_delay_s={self.max_delay_s!r})"
            )
        if self.budget_s is not None:
            _check_real(self.budget_s, "budget_s", minimum=0.0)


@dataclass(frozen=True)
class ScheduledRetry:
    """One retry in a computed schedule.

    ``retry`` is 1-based.  ``low_s``/``high_s`` are the jitter bounds,
    ``delay_s`` the jittered delay, and ``cumulative_s`` the total of all delays
    up to and including this one.
    """

    retry: int
    nominal_s: float
    low_s: float
    high_s: float
    delay_s: float
    cumulative_s: float


@dataclass(frozen=True)
class Schedule:
    """Result of :func:`build_schedule`.

    ``retries`` is ordered by ascending retry number.  ``truncated`` is true
    when the budget stopped the schedule before ``max_retries`` was reached.
    """

    retries: Tuple[ScheduledRetry, ...]
    total_s: float
    truncated: bool


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_int(value: object, name: str, *, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RetryScheduleError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise RetryScheduleError(f"{name} must be >= {minimum}, got {value}")


def _check_real(
    value: object,
    name: str,
    *,
    minimum: float,
    maximum: Optional[float] = None,
) -> None:
    if not _is_real(value):
        raise RetryScheduleError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    if number < minimum:
        raise RetryScheduleError(f"{name} must be >= {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        raise RetryScheduleError(f"{name} must be <= {maximum}, got {value!r}")


def _check_policy(policy: object) -> RetryPolicy:
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    return policy


def _check_retry(retry: object, policy: RetryPolicy) -> None:
    if not isinstance(retry, int) or isinstance(retry, bool):
        raise RetryScheduleError(f"retry must be an int, got {type(retry).__name__}")
    if retry < 1:
        raise RetryScheduleError(f"retry must be >= 1, got {retry}")


def nominal_delay(policy: RetryPolicy, retry: int) -> float:
    """Return the capped exponential delay for 1-based ``retry``."""
    _check_policy(policy)
    _check_retry(retry, policy)
    # Compute in float space but avoid overflow for very large retry numbers:
    # once the cap is reached further growth is irrelevant.
    if policy.base_delay_s == 0.0:
        return 0.0
    try:
        raw = policy.base_delay_s * (policy.multiplier ** (retry - 1))
    except OverflowError:
        return float(policy.max_delay_s)
    return float(min(policy.max_delay_s, raw))


def jitter_bounds(policy: RetryPolicy, retry: int) -> Tuple[float, float]:
    """Return the inclusive ``(low, high)`` jitter band for ``retry``.

    The band is centred on the nominal delay with half-width
    ``nominal * jitter_ratio``, clamped to ``[0, max_delay_s]``.
    """
    nominal = nominal_delay(policy, retry)
    spread = nominal * policy.jitter_ratio
    low = max(0.0, nominal - spread)
    high = min(float(policy.max_delay_s), nominal + spread)
    return float(low), float(high)


def jitter_delay(policy: RetryPolicy, retry: int, fraction: float) -> float:
    """Map ``fraction`` in ``[0, 1]`` onto the jitter band for ``retry``.

    ``0`` selects the low bound, ``1`` the high bound.
    """
    _check_real(fraction, "fraction", minimum=0.0, maximum=1.0)
    low, high = jitter_bounds(policy, retry)
    return float(low + (high - low) * float(fraction))


def within_budget(schedule: Iterable[ScheduledRetry], budget_s: Optional[float]) -> bool:
    """Return True if the total of the schedule's delays fits in ``budget_s``.

    ``None`` means unbounded.  The schedule is checked as given, so a
    non-contiguous or out-of-order schedule is summed in the order supplied.
    """
    if budget_s is not None:
        _check_real(budget_s, "budget_s", minimum=0.0)
    total = 0.0
    for item in schedule:
        if not isinstance(item, ScheduledRetry):
            raise RetryScheduleError(
                f"schedule items must be ScheduledRetry, got {type(item).__name__}"
            )
        total += item.delay_s
    return budget_s is None or total <= float(budget_s)


def build_schedule(
    policy: RetryPolicy,
    *,
    jitter_fractions: Optional[Iterable[float]] = None,
    seed: int = 0,
) -> Schedule:
    """Compute the full retry schedule for ``policy``.

    ``jitter_fractions`` supplies one value in ``[0, 1]`` per retry, in order.
    If it is shorter than ``max_retries`` the schedule raises, so that a
    truncated input cannot silently change the result.  When omitted, the
    fractions are drawn from ``random.Random(seed)``.

    Retries are appended while the cumulative delay stays within
    ``policy.budget_s``; the first retry that would exceed the budget stops the
    schedule and sets ``truncated``.
    """
    _check_policy(policy)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise RetryScheduleError(f"seed must be an int, got {type(seed).__name__}")

    fractions: Optional[list] = None
    if jitter_fractions is not None:
        fractions = list(jitter_fractions)
        if len(fractions) < policy.max_retries:
            raise RetryScheduleError(
                f"jitter_fractions must provide at least {policy.max_retries} values, "
                f"got {len(fractions)}"
            )
        for index, value in enumerate(fractions):
            _check_real(value, f"jitter_fractions[{index}]", minimum=0.0, maximum=1.0)

    rng = random.Random(seed)
    retries = []
    cumulative = 0.0
    truncated = False
    for retry in range(1, policy.max_retries + 1):
        if fractions is not None:
            fraction = float(fractions[retry - 1])
        else:
            fraction = rng.random()
        delay = jitter_delay(policy, retry, fraction)
        new_total = cumulative + delay
        if policy.budget_s is not None and new_total > float(policy.budget_s):
            truncated = True
            break
        cumulative = new_total
        low, high = jitter_bounds(policy, retry)
        retries.append(
            ScheduledRetry(
                retry=retry,
                nominal_s=nominal_delay(policy, retry),
                low_s=low,
                high_s=high,
                delay_s=delay,
                cumulative_s=cumulative,
            )
        )
    return Schedule(retries=tuple(retries), total_s=cumulative, truncated=truncated)
