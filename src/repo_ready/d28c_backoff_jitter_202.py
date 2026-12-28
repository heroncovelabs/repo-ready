"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_backoff`` turns a ``BackoffPolicy`` into the ordered schedule of
retry delays.  Each delay follows the "decorrelated jitter" rule::

    delay = min(max_delay, uniform(base_delay, previous * multiplier))

where ``previous`` starts at ``base_delay``.  The random stream comes from a
private ``random.Random(seed)``, so the same policy always yields the same
schedule.  When ``total_timeout`` is set, the cumulative delay never exceeds
it: the final delay is truncated to the remaining budget and the schedule
stops there.

``parse_policy`` builds a policy from a loosely typed mapping (for example a
decoded JSON record), rejecting unknown keys and malformed values with
``BackoffError``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass


class BackoffError(ValueError):
    """Raised when a backoff policy or policy record is invalid."""


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters for a retry schedule; validated on construction.

    ``base_delay`` and ``max_delay`` are in seconds with
    ``0 < base_delay <= max_delay``; ``multiplier`` is at least 1;
    ``max_attempts`` is the number of retries (0 gives an empty schedule);
    ``total_timeout`` caps the summed delays, or ``None`` for no cap.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 3.0
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        _require_number("base_delay", self.base_delay)
        _require_number("max_delay", self.max_delay)
        _require_number("multiplier", self.multiplier)
        _require_int("max_attempts", self.max_attempts)
        _require_int("seed", self.seed)
        if self.base_delay <= 0:
            raise BackoffError("base_delay must be greater than 0")
        if self.max_delay < self.base_delay:
            raise BackoffError("max_delay must be at least base_delay")
        if self.multiplier < 1:
            raise BackoffError("multiplier must be at least 1")
        if self.max_attempts < 0:
            raise BackoffError("max_attempts must not be negative")
        if self.total_timeout is not None:
            _require_number("total_timeout", self.total_timeout)
            if self.total_timeout < 0:
                raise BackoffError("total_timeout must not be negative")


@dataclass(frozen=True)
class RetryDelay:
    """One scheduled retry: 1-based ``attempt``, its ``delay``, and the
    cumulative ``elapsed`` delay including this one."""

    attempt: int
    delay: float
    elapsed: float


_FIELDS = ("base_delay", "max_delay", "max_attempts", "multiplier", "total_timeout", "seed")
_REQUIRED = ("base_delay", "max_delay", "max_attempts")


def compute_backoff(policy: BackoffPolicy) -> tuple[RetryDelay, ...]:
    """Return the retry schedule for ``policy``, ordered by attempt."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffError("policy must be a BackoffPolicy")
    rng = random.Random(policy.seed)
    schedule: list[RetryDelay] = []
    previous = policy.base_delay
    elapsed = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        upper = previous * policy.multiplier
        delay = min(policy.max_delay, rng.uniform(policy.base_delay, upper))
        previous = delay
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if remaining <= 0:
                break
            delay = min(delay, remaining)
        elapsed += delay
        schedule.append(RetryDelay(attempt, delay, elapsed))
    return tuple(schedule)


def parse_policy(record: Mapping[str, object]) -> BackoffPolicy:
    """Build a ``BackoffPolicy`` from a mapping, rejecting malformed records."""
    if not isinstance(record, Mapping):
        raise BackoffError("policy record must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _FIELDS)
    if unknown:
        raise BackoffError(f"unknown policy fields: {', '.join(unknown)}")
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        raise BackoffError(f"missing policy fields: {', '.join(missing)}")
    return BackoffPolicy(**record)  # type: ignore[arg-type]


def _require_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffError(f"{name} must be a number")
    if not math.isfinite(value):
        raise BackoffError(f"{name} must be finite")


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffError(f"{name} must be an integer")
