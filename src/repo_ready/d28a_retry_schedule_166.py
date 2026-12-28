"""Deterministic capped exponential backoff schedules (variant d28a-166).

A :class:`RetryPolicy` describes how long to wait before each retry: the
nominal delay before retry ``n`` (1-based) is
``min(base_delay_s * multiplier ** (n - 1), max_delay_s)``.  Jitter is not
sampled; instead every :class:`RetryAttempt` carries the inclusive bounds
``[delay_s * (1 - jitter_ratio), min(delay_s * (1 + jitter_ratio), max_delay_s)]``
that any jittered delay must fall within, so schedules are fully
deterministic and reproducible.

:func:`compute_schedule` builds the ordered schedule, :func:`check_budget`
reports whether its worst-case total wait fits a wall-clock budget, and
:func:`policy_from_mapping` validates loosely typed records (for example
parsed JSON) into a policy.  Invalid input raises :class:`RetryScheduleError`.
All values are in seconds and rounded to microseconds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

MAX_ATTEMPTS_LIMIT = 1000
_PRECISION = 6
_POLICY_FIELDS = (
    "base_delay_s",
    "multiplier",
    "max_delay_s",
    "max_attempts",
    "jitter_ratio",
)
_REQUIRED_FIELDS = frozenset(_POLICY_FIELDS[:4])


class RetryScheduleError(ValueError):
    """Raised for malformed policies, records or budgets."""


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    return float(value)


def _round(value: float) -> float:
    return round(value, _PRECISION)


@dataclass(frozen=True)
class RetryPolicy:
    """Validated parameters of a capped exponential backoff."""

    base_delay_s: float
    multiplier: float
    max_delay_s: float
    max_attempts: int
    jitter_ratio: float = 0.0

    def __post_init__(self) -> None:
        base = _check_number("base_delay_s", self.base_delay_s)
        multiplier = _check_number("multiplier", self.multiplier)
        cap = _check_number("max_delay_s", self.max_delay_s)
        jitter = _check_number("jitter_ratio", self.jitter_ratio)
        if base < 0:
            raise RetryScheduleError(f"base_delay_s must be >= 0, got {base!r}")
        if multiplier < 1:
            raise RetryScheduleError(f"multiplier must be >= 1, got {multiplier!r}")
        if cap < base:
            raise RetryScheduleError(
                f"max_delay_s must be >= base_delay_s ({base!r}), got {cap!r}"
            )
        if not 0 <= jitter <= 1:
            raise RetryScheduleError(f"jitter_ratio must be between 0 and 1, got {jitter!r}")
        attempts = self.max_attempts
        if isinstance(attempts, bool) or not isinstance(attempts, int):
            raise RetryScheduleError(
                f"max_attempts must be an integer, got {type(attempts).__name__}"
            )
        if not 0 <= attempts <= MAX_ATTEMPTS_LIMIT:
            raise RetryScheduleError(
                f"max_attempts must be between 0 and {MAX_ATTEMPTS_LIMIT}, got {attempts!r}"
            )
        object.__setattr__(self, "base_delay_s", base)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "max_delay_s", cap)
        object.__setattr__(self, "jitter_ratio", jitter)


@dataclass(frozen=True)
class RetryAttempt:
    """One retry: its nominal delay, jitter bounds and cumulative bounds."""

    attempt: int
    delay_s: float
    min_delay_s: float
    max_delay_s: float
    cumulative_min_s: float
    cumulative_max_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """Retries in attempt order with best- and worst-case total waits."""

    policy: RetryPolicy
    attempts: tuple[RetryAttempt, ...]

    @property
    def total_min_s(self) -> float:
        return self.attempts[-1].cumulative_min_s if self.attempts else 0.0

    @property
    def total_max_s(self) -> float:
        return self.attempts[-1].cumulative_max_s if self.attempts else 0.0


@dataclass(frozen=True)
class BudgetCheck:
    """Outcome of comparing a schedule's worst case to a wall-clock budget.

    ``attempts_within_budget`` counts the leading retries whose cumulative
    worst-case wait does not exceed ``budget_s``.
    """

    budget_s: float
    worst_case_s: float
    attempts_within_budget: int

    @property
    def fits(self) -> bool:
        return self.worst_case_s <= self.budget_s


def compute_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Return the deterministic backoff schedule for ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(
            f"policy must be a RetryPolicy, got {type(policy).__name__}"
        )
    attempts: list[RetryAttempt] = []
    delay = policy.base_delay_s
    total_min = total_max = 0.0
    for number in range(1, policy.max_attempts + 1):
        low = _round(delay * (1 - policy.jitter_ratio))
        high = _round(min(delay * (1 + policy.jitter_ratio), policy.max_delay_s))
        total_min = _round(total_min + low)
        total_max = _round(total_max + high)
        attempts.append(RetryAttempt(number, _round(delay), low, high, total_min, total_max))
        # Growing from the capped value keeps the delay finite for any attempt count.
        delay = min(delay * policy.multiplier, policy.max_delay_s)
    return RetrySchedule(policy, tuple(attempts))


def check_budget(schedule: RetrySchedule, budget_s: float) -> BudgetCheck:
    """Compare the worst-case total wait of ``schedule`` against ``budget_s``."""
    if not isinstance(schedule, RetrySchedule):
        raise RetryScheduleError(
            f"schedule must be a RetrySchedule, got {type(schedule).__name__}"
        )
    budget = _check_number("budget_s", budget_s)
    if budget < 0:
        raise RetryScheduleError(f"budget_s must be >= 0, got {budget!r}")
    within = sum(1 for attempt in schedule.attempts if attempt.cumulative_max_s <= budget)
    return BudgetCheck(budget, schedule.total_max_s, within)


def policy_from_mapping(record: Mapping[str, object]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a record such as parsed JSON."""
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _POLICY_FIELDS)
    if unknown:
        raise RetryScheduleError(f"unknown policy field(s): {', '.join(unknown)}")
    missing = sorted(_REQUIRED_FIELDS.difference(record))
    if missing:
        raise RetryScheduleError(f"missing policy field(s): {', '.join(missing)}")
    return RetryPolicy(**record)  # type: ignore[arg-type]
