"""Deterministic capped exponential backoff schedules (variant d28a-126).

``compute_schedule`` expands a ``RetryPolicy`` into one ``RetryDelay`` per
retry, ordered by attempt number.  The nominal delay before retry ``n`` is
``base_delay * multiplier ** (n - 1)`` capped at ``max_delay``.  Jitter is not
sampled: each entry instead carries the bounds a jittered sleep may take,
``[nominal * (1 - jitter), nominal]``, so ``jitter=0`` means no jitter and
``jitter=1`` means "full jitter".  Cumulative bounds are checked against the
optional total wall-clock ``budget``.

``policy_from_mapping`` builds a policy from a loosely typed record (for
example parsed JSON or TOML) and rejects missing, unknown, or mistyped fields.
Every invalid input raises ``RetryScheduleError`` with a message naming the
offending field.  The module is pure: no clocks, randomness, or I/O.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

MAX_RETRIES = 10_000

_REQUIRED_FIELDS = ("base_delay", "max_delay", "retries")
_OPTIONAL_FIELDS = ("multiplier", "jitter", "budget")


class RetryScheduleError(ValueError):
    """Raised when a retry policy or policy record is invalid."""


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise RetryScheduleError(f"{name} must be finite, got an integer too large") from None
    if not math.isfinite(number):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class RetryPolicy:
    """Parameters of a capped exponential backoff.

    ``base_delay``, ``max_delay`` and ``budget`` are in seconds; ``retries`` is
    the number of delays to schedule (0 yields an empty schedule); ``jitter``
    is the fraction in ``[0, 1]`` by which a delay may be shortened; ``budget``
    of ``None`` disables the wall-clock check.
    """

    base_delay: float
    max_delay: float
    retries: int
    multiplier: float = 2.0
    jitter: float = 0.0
    budget: float | None = None

    def __post_init__(self) -> None:
        base_delay = _check_number("base_delay", self.base_delay)
        max_delay = _check_number("max_delay", self.max_delay)
        multiplier = _check_number("multiplier", self.multiplier)
        jitter = _check_number("jitter", self.jitter)
        if base_delay < 0:
            raise RetryScheduleError(f"base_delay must be >= 0, got {base_delay!r}")
        if max_delay < base_delay:
            raise RetryScheduleError(
                f"max_delay must be >= base_delay ({base_delay!r}), got {max_delay!r}"
            )
        if multiplier < 1:
            raise RetryScheduleError(f"multiplier must be >= 1, got {multiplier!r}")
        if not 0 <= jitter <= 1:
            raise RetryScheduleError(f"jitter must be between 0 and 1, got {jitter!r}")
        if isinstance(self.retries, bool) or not isinstance(self.retries, int):
            raise RetryScheduleError(
                f"retries must be an integer, got {type(self.retries).__name__}"
            )
        if not 0 <= self.retries <= MAX_RETRIES:
            raise RetryScheduleError(
                f"retries must be between 0 and {MAX_RETRIES}, got {self.retries!r}"
            )
        if self.budget is not None:
            budget = _check_number("budget", self.budget)
            if budget < 0:
                raise RetryScheduleError(f"budget must be >= 0, got {budget!r}")


@dataclass(frozen=True)
class RetryDelay:
    """The sleep before one retry and the running totals up to it.

    ``min_delay``/``max_delay`` bound the jittered sleep; ``cumulative_min``/
    ``cumulative_max`` bound the total time slept up to and including it.
    ``within_budget`` is true when ``cumulative_max`` does not exceed the
    policy budget (always true without a budget).
    """

    attempt: int
    nominal_delay: float
    min_delay: float
    max_delay: float
    cumulative_min: float
    cumulative_max: float
    within_budget: bool


@dataclass(frozen=True)
class RetrySchedule:
    """Every scheduled delay, ordered by ``attempt`` starting at 1."""

    delays: tuple[RetryDelay, ...]
    budget: float | None

    @property
    def total_min(self) -> float:
        return self.delays[-1].cumulative_min if self.delays else 0.0

    @property
    def total_max(self) -> float:
        return self.delays[-1].cumulative_max if self.delays else 0.0

    @property
    def within_budget(self) -> bool:
        """True when even the worst-case total sleep fits the budget."""
        return all(delay.within_budget for delay in self.delays)

    @property
    def first_over_budget(self) -> int | None:
        """The first attempt whose worst-case cumulative sleep exceeds the budget."""
        for delay in self.delays:
            if not delay.within_budget:
                return delay.attempt
        return None


def compute_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Expand ``policy`` into its deterministic backoff schedule."""
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    delays = []
    nominal = float(policy.base_delay)
    cumulative_min = cumulative_max = 0.0
    for attempt in range(1, policy.retries + 1):
        if attempt > 1:
            # Multiplying step by step and capping avoids overflowing ``**``.
            nominal = min(nominal * policy.multiplier, float(policy.max_delay))
        low = nominal * (1 - policy.jitter)
        cumulative_min += low
        cumulative_max += nominal
        delays.append(
            RetryDelay(
                attempt=attempt,
                nominal_delay=nominal,
                min_delay=low,
                max_delay=nominal,
                cumulative_min=cumulative_min,
                cumulative_max=cumulative_max,
                within_budget=policy.budget is None or cumulative_max <= policy.budget,
            )
        )
    budget = None if policy.budget is None else float(policy.budget)
    return RetrySchedule(delays=tuple(delays), budget=budget)


def policy_from_mapping(record: Mapping[str, object]) -> RetryPolicy:
    """Build a ``RetryPolicy`` from a record such as parsed JSON.

    ``base_delay``, ``max_delay`` and ``retries`` are required; ``multiplier``,
    ``jitter`` and ``budget`` are optional.  Unknown keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"record must be a mapping, got {type(record).__name__}")
    non_string = [key for key in record if not isinstance(key, str)]
    if non_string:
        raise RetryScheduleError("record keys must be strings")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise RetryScheduleError(f"record is missing required field(s): {', '.join(missing)}")
    unknown = sorted(set(record) - set(_REQUIRED_FIELDS) - set(_OPTIONAL_FIELDS))
    if unknown:
        raise RetryScheduleError(f"record has unknown field(s): {', '.join(unknown)}")
    return RetryPolicy(**record)  # type: ignore[arg-type]
