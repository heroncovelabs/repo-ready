"""Deterministic capped exponential backoff schedules (variant d28a-046).

The module is pure: it performs no I/O, reads no clock, draws no random
numbers and has no third-party dependencies.

A schedule for a ``RetryPolicy`` contains one ``ScheduledAttempt`` per retry
(``max_attempts - 1`` entries).  The nominal delay of retry ``n`` (1-based) is
``min(base_delay * multiplier ** (n - 1), max_delay)``.  Jitter widens each
nominal delay into a closed interval ``[nominal * (1 - jitter),
nominal * (1 + jitter)]`` clamped to ``[0, max_delay]``.  ``jittered_delay``
picks a concrete value inside those bounds from an explicit ``fraction`` in
``[0, 1]`` so results stay reproducible.

Budget checks use worst-case (upper-bound) cumulative delays, so a schedule
that "fits" a wall-clock budget is guaranteed to fit whatever jitter is drawn.

Invalid input raises ``RetryScheduleError`` (a ``ValueError``) with a message
naming the offending field.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

__all__ = [
    "MAX_ATTEMPTS",
    "BudgetCheck",
    "RetryPolicy",
    "RetryScheduleError",
    "ScheduledAttempt",
    "Schedule",
    "build_schedule",
    "check_budget",
    "jittered_delay",
    "policy_from_mapping",
    "truncate_to_budget",
]

MAX_ATTEMPTS: Final[int] = 1000
_POLICY_FIELDS: Final[frozenset[str]] = frozenset(
    {"base_delay", "multiplier", "max_delay", "max_attempts", "jitter", "total_budget"}
)
_REQUIRED_FIELDS: Final[frozenset[str]] = frozenset(
    {"base_delay", "multiplier", "max_delay", "max_attempts"}
)


class RetryScheduleError(ValueError):
    """Raised when a retry policy, record, or argument is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Parameters of a capped exponential backoff.

    ``base_delay`` and ``max_delay`` are seconds (``max_delay >= base_delay``),
    ``multiplier >= 1``, ``max_attempts`` in ``[1, MAX_ATTEMPTS]`` counts the
    first try, ``jitter`` in ``[0, 1)`` is the relative half-width of the
    jitter band, and ``total_budget`` (optional, seconds > 0) is the wall-clock
    limit for all retry delays combined.
    """

    base_delay: float
    multiplier: float
    max_delay: float
    max_attempts: int
    jitter: float = 0.0
    total_budget: float | None = None

    def __post_init__(self) -> None:
        _check_positive_float("base_delay", self.base_delay)
        _check_positive_float("max_delay", self.max_delay)
        _check_float_at_least("multiplier", self.multiplier, 1.0)
        _check_int_range("max_attempts", self.max_attempts, 1, MAX_ATTEMPTS)
        _check_float_range("jitter", self.jitter, 0.0, 1.0, upper_exclusive=True)
        if self.max_delay < self.base_delay:
            raise RetryScheduleError(
                f"max_delay ({self.max_delay!r}) must be >= base_delay ({self.base_delay!r})"
            )
        if self.total_budget is not None:
            _check_positive_float("total_budget", self.total_budget)


@dataclass(frozen=True)
class ScheduledAttempt:
    """One retry in a schedule.

    ``index`` is the 1-based retry number.  ``nominal`` is the capped
    exponential delay.  ``low`` and ``high`` bound the jittered delay.
    ``start`` is the nominal cumulative wait before this retry begins, and
    ``worst_end`` is the cumulative upper-bound wait after this retry ends.
    """

    index: int
    nominal: float
    low: float
    high: float
    start: float
    worst_end: float


@dataclass(frozen=True)
class Schedule:
    """Ordered retry attempts for a policy (ascending ``index``)."""

    policy: RetryPolicy
    attempts: tuple[ScheduledAttempt, ...]

    @property
    def retries(self) -> int:
        return len(self.attempts)

    @property
    def worst_case_total(self) -> float:
        return self.attempts[-1].worst_end if self.attempts else 0.0

    @property
    def nominal_total(self) -> float:
        return self.attempts[-1].start + self.attempts[-1].nominal if self.attempts else 0.0


@dataclass(frozen=True)
class BudgetCheck:
    """Outcome of comparing a schedule's worst-case total with a budget."""

    budget: float
    worst_case_total: float
    fits: bool
    retries_within_budget: int


def build_schedule(policy: RetryPolicy) -> Schedule:
    """Build the full retry schedule for ``policy``.

    The schedule is deterministic: equal policies always yield equal schedules.
    ``policy`` must be a ``RetryPolicy``; anything else raises
    ``RetryScheduleError``.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(
            f"policy must be a RetryPolicy, got {type(policy).__name__}"
        )
    attempts: list[ScheduledAttempt] = []
    start = 0.0
    worst = 0.0
    raw = policy.base_delay
    for index in range(1, policy.max_attempts):
        nominal = min(raw, policy.max_delay)
        half = nominal * policy.jitter
        low = max(0.0, nominal - half)
        high = min(policy.max_delay, nominal + half)
        worst += high
        attempts.append(
            ScheduledAttempt(
                index=index,
                nominal=nominal,
                low=low,
                high=high,
                start=start,
                worst_end=worst,
            )
        )
        start += nominal
        raw = min(raw * policy.multiplier, policy.max_delay)
    return Schedule(policy=policy, attempts=tuple(attempts))


def jittered_delay(attempt: ScheduledAttempt, fraction: float) -> float:
    """Return the delay for ``attempt`` at position ``fraction`` in its band.

    ``fraction`` must be a finite number in ``[0, 1]``: ``0`` yields ``low``,
    ``1`` yields ``high``.  No randomness is involved.
    """
    if not isinstance(attempt, ScheduledAttempt):
        raise RetryScheduleError(
            f"attempt must be a ScheduledAttempt, got {type(attempt).__name__}"
        )
    _check_float_range("fraction", fraction, 0.0, 1.0)
    return attempt.low + (attempt.high - attempt.low) * fraction


def check_budget(schedule: Schedule, budget: float) -> BudgetCheck:
    """Compare the schedule's worst-case total delay with ``budget`` seconds."""
    _check_schedule(schedule)
    _check_positive_float("budget", budget)
    within = len(truncate_to_budget(schedule, budget).attempts)
    total = schedule.worst_case_total
    return BudgetCheck(
        budget=float(budget),
        worst_case_total=total,
        fits=total <= budget,
        retries_within_budget=within,
    )


def truncate_to_budget(schedule: Schedule, budget: float) -> Schedule:
    """Return the longest prefix of ``schedule`` whose worst case fits ``budget``."""
    _check_schedule(schedule)
    _check_positive_float("budget", budget)
    kept: list[ScheduledAttempt] = []
    for attempt in schedule.attempts:
        if attempt.worst_end > budget:
            break
        kept.append(attempt)
    return Schedule(policy=schedule.policy, attempts=tuple(kept))


def policy_from_mapping(record: Mapping[str, object]) -> RetryPolicy:
    """Build a ``RetryPolicy`` from a plain mapping such as parsed config.

    Unknown keys, missing required keys, and wrongly typed values raise
    ``RetryScheduleError``.  Keys are reported in sorted order so messages
    are deterministic.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(k) for k in record if k not in _POLICY_FIELDS)
    if unknown:
        raise RetryScheduleError(f"unknown field(s): {', '.join(unknown)}")
    missing = sorted(_REQUIRED_FIELDS - set(record))
    if missing:
        raise RetryScheduleError(f"missing required field(s): {', '.join(missing)}")
    kwargs: dict[str, object] = dict(record)
    return RetryPolicy(**kwargs)  # type: ignore[arg-type]


# --- validation helpers -----------------------------------------------------


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_float_range(
    name: str, value: object, low: float, high: float, *, upper_exclusive: bool = False
) -> None:
    if not _is_real(value) or not math.isfinite(float(value)):  # type: ignore[arg-type]
        raise RetryScheduleError(f"{name} must be a finite number, got {value!r}")
    v = float(value)  # type: ignore[arg-type]
    too_high = v >= high if upper_exclusive else v > high
    if v < low or too_high:
        bound = f"[{low}, {high})" if upper_exclusive else f"[{low}, {high}]"
        raise RetryScheduleError(f"{name} must be in {bound}, got {value!r}")


def _check_positive_float(name: str, value: object) -> None:
    if not _is_real(value) or not math.isfinite(float(value)):  # type: ignore[arg-type]
        raise RetryScheduleError(f"{name} must be a finite number, got {value!r}")
    if float(value) <= 0:  # type: ignore[arg-type]
        raise RetryScheduleError(f"{name} must be > 0, got {value!r}")


def _check_float_at_least(name: str, value: object, low: float) -> None:
    if not _is_real(value) or not math.isfinite(float(value)):  # type: ignore[arg-type]
        raise RetryScheduleError(f"{name} must be a finite number, got {value!r}")
    if float(value) < low:  # type: ignore[arg-type]
        raise RetryScheduleError(f"{name} must be >= {low}, got {value!r}")


def _check_int_range(name: str, value: object, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RetryScheduleError(f"{name} must be an int, got {value!r}")
    if not low <= value <= high:
        raise RetryScheduleError(f"{name} must be in [{low}, {high}], got {value!r}")


def _check_schedule(schedule: object) -> None:
    if not isinstance(schedule, Schedule):
        raise RetryScheduleError(f"schedule must be a Schedule, got {type(schedule).__name__}")
