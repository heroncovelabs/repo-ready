"""Deterministic capped exponential backoff schedules (variant d28a-076).

A :class:`RetryPolicy` describes how long to wait between retries::

    base_delay_s * multiplier ** (n - 1), capped at max_delay_s

for retry ``n`` (1-based).  Jitter is expressed as a ratio ``j`` in ``[0, 1]``:
each retry may wait anywhere between ``nominal * (1 - j)`` and
``nominal * (1 + j)``, with the upper bound capped at ``max_delay_s``.
:func:`compute_retry_schedule` returns these bounds for every retry, together
with the cumulative worst-case wall-clock time, and checks it against an
optional total budget.  :func:`jittered_delay` picks a concrete delay inside
the bounds from a caller-supplied unit value, so the module never draws random
numbers itself and identical inputs always give identical output.

Invalid values raise :class:`RetryScheduleError` (a ``ValueError``) with a
message naming the offending field.  Input values are not echoed back.  The
module is pure: no I/O, no clocks, no global state, standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MULTIPLIER",
    "RetryAttempt",
    "RetryPolicy",
    "RetrySchedule",
    "RetryScheduleError",
    "compute_retry_schedule",
    "jittered_delay",
    "max_retries_within_budget",
    "policy_from_mapping",
]

DEFAULT_MULTIPLIER = 2.0
_POLICY_KEYS = frozenset(
    {"base_delay_s", "max_delay_s", "max_retries", "multiplier", "jitter_ratio", "total_budget_s"}
)
_REQUIRED_KEYS = frozenset({"base_delay_s", "max_delay_s", "max_retries"})


class RetryScheduleError(ValueError):
    """Raised for invalid retry policies, records, or arguments."""


@dataclass(frozen=True)
class RetryPolicy:
    """Validated backoff parameters.

    ``total_budget_s`` is optional; ``None`` means no wall-clock budget.
    ``max_retries`` may be ``0``, which yields an empty schedule.
    """

    base_delay_s: float
    max_delay_s: float
    max_retries: int
    multiplier: float = DEFAULT_MULTIPLIER
    jitter_ratio: float = 0.0
    total_budget_s: float | None = None

    def __post_init__(self) -> None:
        _check_finite_non_negative("base_delay_s", self.base_delay_s)
        _check_finite_non_negative("max_delay_s", self.max_delay_s)
        if self.base_delay_s > self.max_delay_s:
            raise RetryScheduleError("base_delay_s must not exceed max_delay_s")
        _check_int("max_retries", self.max_retries)
        if self.max_retries < 0:
            raise RetryScheduleError("max_retries must be >= 0")
        _check_finite("multiplier", self.multiplier)
        if self.multiplier < 1.0:
            raise RetryScheduleError("multiplier must be >= 1")
        _check_finite("jitter_ratio", self.jitter_ratio)
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise RetryScheduleError("jitter_ratio must be within [0, 1]")
        if self.total_budget_s is not None:
            _check_finite_non_negative("total_budget_s", self.total_budget_s)


@dataclass(frozen=True)
class RetryAttempt:
    """Delay bounds for one retry.

    ``attempt`` is 1-based.  ``cumulative_max_s`` is the worst-case total wait
    up to and including this retry.
    """

    attempt: int
    nominal_delay_s: float
    min_delay_s: float
    max_delay_s: float
    cumulative_max_s: float


@dataclass(frozen=True)
class RetrySchedule:
    """All retry delays in ascending attempt order plus budget results."""

    attempts: tuple[RetryAttempt, ...]
    worst_case_total_s: float
    best_case_total_s: float
    budget_s: float | None

    @property
    def within_budget(self) -> bool:
        """True when no budget is set or the worst-case total fits in it."""
        return self.budget_s is None or self.worst_case_total_s <= self.budget_s


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_finite(name: str, value: Any) -> None:
    if not _is_number(value):
        raise RetryScheduleError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise RetryScheduleError(f"{name} must be finite")


def _check_finite_non_negative(name: str, value: Any) -> None:
    _check_finite(name, value)
    if value < 0:
        raise RetryScheduleError(f"{name} must be >= 0")


def _check_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an integer")


def policy_from_mapping(record: Mapping[str, Any]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a plain mapping.

    Required keys: ``base_delay_s``, ``max_delay_s``, ``max_retries``.
    Optional keys: ``multiplier``, ``jitter_ratio``, ``total_budget_s``.
    Unknown keys and non-mapping input are rejected.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError("policy record must be a mapping")
    keys = set(record.keys())
    non_str = [k for k in keys if not isinstance(k, str)]
    if non_str:
        raise RetryScheduleError("policy record keys must be strings")
    unknown = keys - _POLICY_KEYS
    if unknown:
        raise RetryScheduleError(f"unknown policy field: {sorted(unknown)[0]}")
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise RetryScheduleError(f"missing policy field: {sorted(missing)[0]}")
    kwargs: dict[str, Any] = {
        "base_delay_s": record["base_delay_s"],
        "max_delay_s": record["max_delay_s"],
        "max_retries": record["max_retries"],
    }
    for optional in ("multiplier", "jitter_ratio", "total_budget_s"):
        if optional in record:
            kwargs[optional] = record[optional]
    return RetryPolicy(**kwargs)


def compute_retry_schedule(policy: RetryPolicy) -> RetrySchedule:
    """Return the deterministic delay bounds for every retry in ``policy``.

    The nominal delay for retry ``n`` is ``min(max_delay_s,
    base_delay_s * multiplier ** (n - 1))``.  Its bounds are
    ``nominal * (1 -/+ jitter_ratio)``, with the upper bound capped at
    ``max_delay_s``.  Totals are sums of the per-retry bounds.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError("policy must be a RetryPolicy")
    attempts: list[RetryAttempt] = []
    cumulative_max = 0.0
    best_total = 0.0
    for n in range(1, policy.max_retries + 1):
        raw = policy.base_delay_s * policy.multiplier ** (n - 1)
        nominal = min(policy.max_delay_s, raw)
        low = nominal * (1.0 - policy.jitter_ratio)
        high = min(policy.max_delay_s, nominal * (1.0 + policy.jitter_ratio))
        cumulative_max += high
        best_total += low
        attempts.append(
            RetryAttempt(
                attempt=n,
                nominal_delay_s=nominal,
                min_delay_s=low,
                max_delay_s=high,
                cumulative_max_s=cumulative_max,
            )
        )
    return RetrySchedule(
        attempts=tuple(attempts),
        worst_case_total_s=cumulative_max,
        best_case_total_s=best_total,
        budget_s=policy.total_budget_s,
    )


def jittered_delay(attempt: RetryAttempt, unit: float) -> float:
    """Pick a delay inside ``attempt``'s bounds.

    ``unit`` must be a finite number in ``[0, 1]``: ``0`` gives the minimum
    bound, ``1`` the maximum, and ``0.5`` the midpoint.
    """
    if not isinstance(attempt, RetryAttempt):
        raise RetryScheduleError("attempt must be a RetryAttempt")
    _check_finite("unit", unit)
    if not 0.0 <= unit <= 1.0:
        raise RetryScheduleError("unit must be within [0, 1]")
    return attempt.min_delay_s + (attempt.max_delay_s - attempt.min_delay_s) * unit


def max_retries_within_budget(policy: RetryPolicy, budget_s: float) -> int:
    """Largest number of leading retries whose worst-case total fits in ``budget_s``.

    The result never exceeds ``policy.max_retries``.  ``policy.total_budget_s``
    is ignored; ``budget_s`` is the limit used here.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError("policy must be a RetryPolicy")
    _check_finite_non_negative("budget_s", budget_s)
    schedule = compute_retry_schedule(policy)
    count = 0
    for attempt in schedule.attempts:
        if attempt.cumulative_max_s > budget_s:
            break
        count += 1
    return count
