"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant d28c-242. Each delay is drawn with the "decorrelated jitter" rule::

    delay = min(max_delay, uniform(base_delay, previous * multiplier))

where ``previous`` starts at ``base_delay``. Draws come from a private
``random.Random(seed)`` so the same policy always yields the same schedule.
When ``total_timeout`` is set, the final delay is clipped so the cumulative
sleep never exceeds the budget, and no further delays are produced.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BackoffError",
    "BackoffPolicy",
    "BackoffSchedule",
    "compute_schedule",
    "policy_from_mapping",
]

_REQUIRED_FIELDS = ("base_delay", "max_delay", "max_attempts")
_OPTIONAL_FIELDS = ("multiplier", "total_timeout", "seed")


class BackoffError(ValueError):
    """Raised when a backoff policy or record is invalid."""


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffError(f"{name} must be a number")
    if not math.isfinite(value):
        raise BackoffError(f"{name} must be finite")
    return float(value)


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffError(f"{name} must be an integer")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated backoff parameters; delays and timeouts are in seconds."""

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 3.0
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _check_number("base_delay", self.base_delay)
        cap = _check_number("max_delay", self.max_delay)
        multiplier = _check_number("multiplier", self.multiplier)
        attempts = _check_int("max_attempts", self.max_attempts)
        _check_int("seed", self.seed)
        if base <= 0:
            raise BackoffError("base_delay must be positive")
        if cap < base:
            raise BackoffError("max_delay must be >= base_delay")
        if multiplier < 1:
            raise BackoffError("multiplier must be >= 1")
        if attempts < 0:
            raise BackoffError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            if _check_number("total_timeout", self.total_timeout) < 0:
                raise BackoffError("total_timeout must be >= 0")


@dataclass(frozen=True)
class BackoffSchedule:
    """Delays in retry order, their sum, and whether the timeout cut them short."""

    delays: tuple[float, ...]
    total: float
    timed_out: bool


def compute_schedule(policy: BackoffPolicy) -> BackoffSchedule:
    """Return the deterministic delay schedule for ``policy``."""
    rng = random.Random(policy.seed)
    budget = policy.total_timeout
    delays: list[float] = []
    total = 0.0
    previous = float(policy.base_delay)
    for _ in range(policy.max_attempts):
        upper = previous * policy.multiplier
        delay = min(float(policy.max_delay), rng.uniform(policy.base_delay, upper))
        previous = delay
        if budget is not None and total + delay > budget:
            remaining = budget - total
            if remaining > 0:
                delays.append(remaining)
                total = float(budget)
            return BackoffSchedule(tuple(delays), total, True)
        delays.append(delay)
        total += delay
    return BackoffSchedule(tuple(delays), total, False)


def policy_from_mapping(record: Mapping[str, Any]) -> BackoffPolicy:
    """Build a policy from a plain record, rejecting missing or unknown keys."""
    if not isinstance(record, Mapping):
        raise BackoffError("record must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _REQUIRED_FIELDS + _OPTIONAL_FIELDS)
    if unknown:
        raise BackoffError(f"unknown fields: {', '.join(unknown)}")
    missing = [key for key in _REQUIRED_FIELDS if key not in record]
    if missing:
        raise BackoffError(f"missing fields: {', '.join(missing)}")
    return BackoffPolicy(**record)
