"""Deterministic capped exponential backoff schedules (variant d28a-136).

``build_schedule`` turns a :class:`RetryPolicy` into an ordered tuple of
:class:`RetryDelay` records. Attempt ``n`` (1-based) has a nominal delay of
``min(max_delay_s, base_delay_s * multiplier ** (n - 1))``. Each delay carries
jitter bounds ``[min_delay_s, max_delay_s]`` derived from ``jitter_ratio`` and
capped at the policy maximum; no randomness is involved.

``pick_jittered_delay`` selects a concrete delay inside those bounds from a
caller-supplied ``fraction`` in ``[0, 1]``, so callers that want jitter can
supply their own randomness while the schedule itself stays reproducible.

``check_budget`` compares the schedule's total wall-clock time against a budget
in seconds, both for the nominal total and the worst-case (upper-bound) total.

The module is pure: it uses only the standard library, has no I/O and no
global state, and reports every invalid input with :class:`RetryScheduleError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BudgetCheck",
    "RetryDelay",
    "RetryPolicy",
    "RetryScheduleError",
    "build_schedule",
    "check_budget",
    "pick_jittered_delay",
    "policy_from_mapping",
]

_POLICY_KEYS = frozenset(
    {
        "base_delay_s",
        "multiplier",
        "max_delay_s",
        "max_attempts",
        "jitter_ratio",
        "total_budget_s",
    }
)
_REQUIRED_KEYS = frozenset({"base_delay_s", "max_delay_s", "max_attempts"})


class RetryScheduleError(ValueError):
    """Raised when a retry policy or schedule input is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Parameters of a capped exponential backoff.

    Attributes:
        base_delay_s: Nominal delay before the first retry, in seconds (> 0).
        multiplier: Growth factor per attempt (>= 1).
        max_delay_s: Cap applied to every delay, in seconds (>= base_delay_s).
        max_attempts: Number of retries to schedule (>= 0).
        jitter_ratio: Relative jitter half-width in ``[0, 1)``.
        total_budget_s: Optional wall-clock budget in seconds (>= 0).
    """

    base_delay_s: float
    max_delay_s: float
    max_attempts: int
    multiplier: float = 2.0
    jitter_ratio: float = 0.0
    total_budget_s: float | None = None

    def __post_init__(self) -> None:
        base = _finite_float("base_delay_s", self.base_delay_s)
        mult = _finite_float("multiplier", self.multiplier)
        cap = _finite_float("max_delay_s", self.max_delay_s)
        jitter = _finite_float("jitter_ratio", self.jitter_ratio)
        attempts = _non_negative_int("max_attempts", self.max_attempts)
        budget = None if self.total_budget_s is None else _finite_float("total_budget_s", self.total_budget_s)

        if base <= 0:
            raise RetryScheduleError(f"base_delay_s must be > 0, got {base!r}")
        if mult < 1:
            raise RetryScheduleError(f"multiplier must be >= 1, got {mult!r}")
        if cap < base:
            raise RetryScheduleError(f"max_delay_s ({cap!r}) must be >= base_delay_s ({base!r})")
        if not 0 <= jitter < 1:
            raise RetryScheduleError(f"jitter_ratio must be in [0, 1), got {jitter!r}")
        if budget is not None and budget < 0:
            raise RetryScheduleError(f"total_budget_s must be >= 0, got {budget!r}")

        # Normalise to canonical types so equal policies compare equal.
        object.__setattr__(self, "base_delay_s", base)
        object.__setattr__(self, "multiplier", mult)
        object.__setattr__(self, "max_delay_s", cap)
        object.__setattr__(self, "max_attempts", attempts)
        object.__setattr__(self, "jitter_ratio", jitter)
        object.__setattr__(self, "total_budget_s", budget)


@dataclass(frozen=True)
class RetryDelay:
    """One scheduled retry.

    Attributes:
        attempt: 1-based retry index.
        nominal_s: Capped exponential delay without jitter.
        min_s: Lower jitter bound (>= 0).
        max_s: Upper jitter bound (<= the policy cap).
    """

    attempt: int
    nominal_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class BudgetCheck:
    """Outcome of comparing a schedule with a wall-clock budget.

    Attributes:
        budget_s: The budget that was checked.
        nominal_total_s: Sum of nominal delays.
        worst_case_total_s: Sum of upper jitter bounds.
        fits_nominal: ``nominal_total_s <= budget_s``.
        fits_worst_case: ``worst_case_total_s <= budget_s``.
    """

    budget_s: float
    nominal_total_s: float
    worst_case_total_s: float
    fits_nominal: bool
    fits_worst_case: bool


def _finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryScheduleError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise RetryScheduleError(f"{name} must be finite, got {value!r}")
    return result


def _non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryScheduleError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise RetryScheduleError(f"{name} must be >= 0, got {value!r}")
    return value


def build_schedule(policy: RetryPolicy) -> tuple[RetryDelay, ...]:
    """Return the ordered retry delays for ``policy``.

    The result is empty when ``max_attempts`` is 0. Delays are ordered by
    ``attempt`` ascending, and the output depends only on ``policy``.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryScheduleError(f"policy must be a RetryPolicy, got {type(policy).__name__}")

    delays: list[RetryDelay] = []
    nominal = min(policy.max_delay_s, policy.base_delay_s)
    for attempt in range(1, policy.max_attempts + 1):
        if attempt > 1:
            # Multiply the capped value rather than using a power, which
            # overflows for large attempt counts.
            nominal = min(policy.max_delay_s, nominal * policy.multiplier)
        low = max(0.0, nominal * (1.0 - policy.jitter_ratio))
        high = min(policy.max_delay_s, nominal * (1.0 + policy.jitter_ratio))
        delays.append(RetryDelay(attempt=attempt, nominal_s=nominal, min_s=low, max_s=high))
    return tuple(delays)


def pick_jittered_delay(delay: RetryDelay, fraction: float) -> float:
    """Return the point ``fraction`` of the way from ``min_s`` to ``max_s``.

    ``fraction`` must be a finite number in ``[0, 1]``; ``0`` gives the lower
    bound and ``1`` the upper bound.
    """
    if not isinstance(delay, RetryDelay):
        raise RetryScheduleError(f"delay must be a RetryDelay, got {type(delay).__name__}")
    frac = _finite_float("fraction", fraction)
    if not 0.0 <= frac <= 1.0:
        raise RetryScheduleError(f"fraction must be in [0, 1], got {fraction!r}")
    return delay.min_s + (delay.max_s - delay.min_s) * frac


def check_budget(schedule: tuple[RetryDelay, ...] | list[RetryDelay], budget_s: float) -> BudgetCheck:
    """Compare the total time of ``schedule`` with ``budget_s`` seconds.

    An empty schedule has a total of 0 and therefore fits any budget >= 0.
    """
    budget = _finite_float("budget_s", budget_s)
    if budget < 0:
        raise RetryScheduleError(f"budget_s must be >= 0, got {budget!r}")
    delays = tuple(schedule)
    for item in delays:
        if not isinstance(item, RetryDelay):
            raise RetryScheduleError(f"schedule items must be RetryDelay, got {type(item).__name__}")
    nominal_total = math.fsum(d.nominal_s for d in delays)
    worst_total = math.fsum(d.max_s for d in delays)
    return BudgetCheck(
        budget_s=budget,
        nominal_total_s=nominal_total,
        worst_case_total_s=worst_total,
        fits_nominal=nominal_total <= budget,
        fits_worst_case=worst_total <= budget,
    )


def policy_from_mapping(record: Mapping[str, Any]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a plain mapping such as parsed JSON.

    Required keys: ``base_delay_s``, ``max_delay_s``, ``max_attempts``.
    Optional keys: ``multiplier`` (default 2.0), ``jitter_ratio`` (default 0.0),
    ``total_budget_s`` (default None). Missing or unknown keys are errors.
    """
    if not isinstance(record, Mapping):
        raise RetryScheduleError(f"policy record must be a mapping, got {type(record).__name__}")
    keys = set(record.keys())
    non_str = [k for k in keys if not isinstance(k, str)]
    if non_str:
        raise RetryScheduleError(f"policy record keys must be strings, got {non_str[0]!r}")
    missing = sorted(_REQUIRED_KEYS - keys)
    if missing:
        raise RetryScheduleError(f"policy record is missing keys: {', '.join(missing)}")
    unknown = sorted(keys - _POLICY_KEYS)
    if unknown:
        raise RetryScheduleError(f"policy record has unknown keys: {', '.join(unknown)}")
    kwargs = {k: record[k] for k in keys}
    return RetryPolicy(**kwargs)
