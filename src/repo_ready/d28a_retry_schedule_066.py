"""Deterministic capped exponential backoff schedules (variant d28a-066).

``compute_schedule`` expands a ``RetryPolicy`` into one ``RetryDelay`` per
retry, in attempt order.  The nominal delay before retry ``n`` (1-based) is
``base_delay_s * multiplier ** (n - 1)`` capped at ``max_delay_s``.  Jitter is
described by bounds rather than sampled, so results never depend on a random
source: each delay may vary by ``jitter`` (a fraction of the nominal delay) in
either direction, and the upper bound never exceeds ``max_delay_s``.

When the policy sets ``budget_s``, the schedule reports whether the
worst-case total wait (the sum of upper bounds) fits within that wall-clock
budget.  ``policy_from_record`` builds a policy from a plain mapping, such as
parsed JSON, rejecting unknown keys and wrongly typed values.

Everything here is pure: no sleeping, clocks, randomness, or I/O.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


class RetryScheduleError(ValueError):
    """Raised when a retry policy or policy record is invalid."""


def _check_number(name: str, value: object, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    if value < minimum:
        raise RetryScheduleError(f"{name} must be >= {minimum:g}, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class RetryPolicy:
    """Parameters of a capped exponential backoff.

    ``max_attempts`` counts retries, so ``0`` yields an empty schedule.
    ``jitter`` is a fraction in ``[0, 1]``; ``budget_s`` is an optional total
    wall-clock limit in seconds for all waits combined.
    """

    base_delay_s: float
    max_delay_s: float
    max_attempts: int
    multiplier: float = 2.0
    jitter: float = 0.0
    budget_s: float | None = None

    def __post_init__(self) -> None:
        _check_number("base_delay_s", self.base_delay_s)
        _check_number("max_delay_s", self.max_delay_s)
        if self.max_delay_s < self.base_delay_s:
            raise RetryScheduleError(
                f"max_delay_s ({self.max_delay_s!r}) must be >= base_delay_s ({self.base_delay_s!r})"
            )
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise RetryScheduleError(
                f"max_attempts must be an int, got {type(self.max_attempts).__name__}"
            )
        if self.max_attempts < 0:
            raise RetryScheduleError(f"max_attempts must be >= 0, got {self.max_attempts!r}")
        _check_number("multiplier", self.multiplier, minimum=1.0)
        if _check_number("jitter", self.jitter) > 1.0:
            raise RetryScheduleError(f"jitter must be <= 1, got {self.jitter!r}")
        if self.budget_s is not None:
            _check_number("budget_s", self.budget_s)


@dataclass(frozen=True)
class RetryDelay:
    """The wait before one retry: nominal delay and its jitter bounds."""

    attempt: int
    delay_s: float
    min_delay_s: float
    max_delay_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """All retry delays in attempt order, with totals and budget status."""

    delays: tuple[RetryDelay, ...]
    budget_s: float | None = None

    @property
    def total_delay_s(self) -> float:
        return math.fsum(d.delay_s for d in self.delays)

    @property
    def total_min_delay_s(self) -> float:
        return math.fsum(d.min_delay_s for d in self.delays)

    @property
    def total_max_delay_s(self) -> float:
        return math.fsum(d.max_delay_s for d in self.delays)

    @property
    def within_budget(self) -> bool:
        """True when the worst-case total wait fits the budget (or none is set)."""
        return self.budget_s is None or self.total_max_delay_s <= self.budget_s


def compute_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Expand ``policy`` into its deterministic retry schedule."""
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    delays = []
    nominal = float(policy.base_delay_s)
    cap = float(policy.max_delay_s)
    for attempt in range(1, policy.max_attempts + 1):
        delay = min(nominal, cap)
        spread = delay * policy.jitter
        delays.append(RetryDelay(attempt, delay, delay - spread, min(delay + spread, cap)))
        # Stop growing once capped so huge attempt counts cannot overflow.
        if nominal < cap:
            nominal *= policy.multiplier
    return RetrySchedule(tuple(delays), policy.budget_s)


_RECORD_KEYS = frozenset(
    {"base_delay_s", "max_delay_s", "max_attempts", "multiplier", "jitter", "budget_s"}
)
_REQUIRED_KEYS = ("base_delay_s", "max_delay_s", "max_attempts")


def policy_from_record(record: Mapping[str, object]) -> RetryPolicy:
    """Build a ``RetryPolicy`` from a mapping, rejecting malformed records."""
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
    if unknown:
        raise RetryScheduleError(f"unknown record keys: {', '.join(unknown)}")
    missing = [key for key in _REQUIRED_KEYS if key not in record]
    if missing:
        raise RetryScheduleError(f"missing record keys: {', '.join(missing)}")
    return RetryPolicy(**record)  # type: ignore[arg-type]
