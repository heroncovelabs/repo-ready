"""Deterministic capped exponential backoff schedules (variant d28a-026).

``build_schedule`` turns a ``RetryPolicy`` into an ordered tuple of
``RetryAttempt`` records.  Attempt ``n`` (1-based, the wait before retry ``n``)
has a nominal delay of ``min(max_delay_s, base_delay_s * multiplier ** (n - 1))``.
Jitter is expressed as bounds rather than random draws: each attempt's delay
lies in ``[min_delay_s, max_delay_s]`` where the bounds are the nominal delay
widened by ``jitter_ratio`` and re-capped at ``max_delay_s``.  ``jitter_at``
maps a caller-supplied unit value in ``[0, 1]`` into those bounds, so the same
inputs always yield the same output.

If ``total_budget_s`` is given, the schedule is truncated to the longest prefix
whose worst-case cumulative delay (sum of ``max_delay_s``) fits in the budget.

The module is pure: no I/O, no clocks, no randomness, no global state.
Invalid arguments raise ``RetryScheduleError`` (a ``ValueError``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "MAX_ATTEMPTS_LIMIT",
    "RetryAttempt",
    "RetryPolicy",
    "RetrySchedule",
    "RetryScheduleError",
    "build_schedule",
    "jitter_at",
    "within_budget",
]

MAX_ATTEMPTS_LIMIT = 10_000


class RetryScheduleError(ValueError):
    """Raised when a policy, record, or argument is invalid."""


def _require_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    return number


def _require_int(name: str, value: object, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an int, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise RetryScheduleError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


@dataclass(frozen=True)
class RetryPolicy:
    """Parameters of a capped exponential backoff.

    - ``max_attempts``: total tries including the first call (>= 1); the
      schedule holds ``max_attempts - 1`` waits.
    - ``base_delay_s``: wait before the first retry (>= 0).
    - ``multiplier``: growth factor per retry (>= 1).
    - ``max_delay_s``: cap on any single wait (>= ``base_delay_s``).
    - ``jitter_ratio``: relative jitter half-width in ``[0, 1]``.
    - ``total_budget_s``: optional wall-clock budget for all waits (>= 0).
    """

    max_attempts: int
    base_delay_s: float
    multiplier: float
    max_delay_s: float
    jitter_ratio: float = 0.0
    total_budget_s: float | None = None

    def __post_init__(self) -> None:
        _require_int("max_attempts", self.max_attempts, 1, MAX_ATTEMPTS_LIMIT)
        base = _require_real("base_delay_s", self.base_delay_s)
        mult = _require_real("multiplier", self.multiplier)
        cap = _require_real("max_delay_s", self.max_delay_s)
        jitter = _require_real("jitter_ratio", self.jitter_ratio)
        if base < 0:
            raise RetryScheduleError(f"base_delay_s must be >= 0, got {base}")
        if mult < 1:
            raise RetryScheduleError(f"multiplier must be >= 1, got {mult}")
        if cap < base:
            raise RetryScheduleError(
                f"max_delay_s ({cap}) must be >= base_delay_s ({base})"
            )
        if not 0 <= jitter <= 1:
            raise RetryScheduleError(f"jitter_ratio must be within [0, 1], got {jitter}")
        if self.total_budget_s is not None:
            budget = _require_real("total_budget_s", self.total_budget_s)
            if budget < 0:
                raise RetryScheduleError(f"total_budget_s must be >= 0, got {budget}")


@dataclass(frozen=True)
class RetryAttempt:
    """One scheduled wait before retry ``index`` (1-based)."""

    index: int
    nominal_delay_s: float
    min_delay_s: float
    max_delay_s: float

    def __post_init__(self) -> None:
        _require_int("index", self.index, 1, MAX_ATTEMPTS_LIMIT)
        nominal = _require_real("nominal_delay_s", self.nominal_delay_s)
        low = _require_real("min_delay_s", self.min_delay_s)
        high = _require_real("max_delay_s", self.max_delay_s)
        if nominal < 0 or low < 0:
            raise RetryScheduleError("delays must be >= 0")
        if not low <= nominal <= high:
            raise RetryScheduleError(
                f"attempt {self.index}: expected min <= nominal <= max, "
                f"got {low} <= {nominal} <= {high}"
            )


@dataclass(frozen=True)
class RetrySchedule:
    """Ordered waits plus budget bookkeeping.

    ``truncated`` is True when the budget removed attempts that the policy
    would otherwise have allowed.  ``worst_case_total_s`` is the sum of the
    ``max_delay_s`` values of the retained attempts.
    """

    attempts: tuple[RetryAttempt, ...]
    worst_case_total_s: float
    truncated: bool


def _nominal_delays(policy: RetryPolicy) -> list[float]:
    """Yield capped delays without ever computing an overflowing power."""
    delays: list[float] = []
    current = float(policy.base_delay_s)
    cap = float(policy.max_delay_s)
    for _ in range(policy.max_attempts - 1):
        delays.append(min(current, cap))
        current = min(current * float(policy.multiplier), cap)
    return delays


def build_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Compute the deterministic backoff schedule for ``policy``.

    Raises ``RetryScheduleError`` if ``policy`` is not a ``RetryPolicy``.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(
            f"policy must be a RetryPolicy, got {type(policy).__name__}"
        )
    jitter = float(policy.jitter_ratio)
    cap = float(policy.max_delay_s)
    attempts: list[RetryAttempt] = []
    total = 0.0
    truncated = False
    budget = None if policy.total_budget_s is None else float(policy.total_budget_s)
    for position, nominal in enumerate(_nominal_delays(policy), start=1):
        low = max(0.0, nominal * (1.0 - jitter))
        high = min(cap, nominal * (1.0 + jitter))
        if budget is not None and total + high > budget:
            truncated = True
            break
        total += high
        attempts.append(
            RetryAttempt(
                index=position,
                nominal_delay_s=nominal,
                min_delay_s=low,
                max_delay_s=high,
            )
        )
    return RetrySchedule(
        attempts=tuple(attempts),
        worst_case_total_s=total,
        truncated=truncated,
    )


def jitter_at(attempt: RetryAttempt, unit: float) -> float:
    """Map ``unit`` in ``[0, 1]`` linearly onto the attempt's jitter bounds."""
    if not isinstance(attempt, RetryAttempt):
        raise RetryScheduleError(
            f"attempt must be a RetryAttempt, got {type(attempt).__name__}"
        )
    value = _require_real("unit", unit)
    if not 0 <= value <= 1:
        raise RetryScheduleError(f"unit must be within [0, 1], got {value}")
    return attempt.min_delay_s + (attempt.max_delay_s - attempt.min_delay_s) * value


def within_budget(schedule: RetrySchedule, budget_s: float) -> bool:
    """True when the worst-case total of ``schedule`` is at most ``budget_s``."""
    if not isinstance(schedule, RetrySchedule):
        raise RetryScheduleError(
            f"schedule must be a RetrySchedule, got {type(schedule).__name__}"
        )
    budget = _require_real("budget_s", budget_s)
    if budget < 0:
        raise RetryScheduleError(f"budget_s must be >= 0, got {budget}")
    return schedule.worst_case_total_s <= budget
