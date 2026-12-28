"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant d28c-012.  A :class:`BackoffPolicy` describes a retry schedule and
:func:`compute_schedule` expands it into an ordered tuple of
:class:`BackoffStep` records, one per retry attempt.

Delays follow the "decorrelated jitter" scheme: each delay is drawn uniformly
from ``[base_delay, previous_delay * multiplier]`` and then capped at
``max_delay``, so the upper bound grows exponentially until it hits the cap.
The draws come from a :class:`random.Random` seeded with ``policy.seed``, so the
same policy always yields the same schedule.  When ``total_timeout`` is set the
schedule stops once the cumulative delay reaches it, and the final delay is
truncated so the cumulative sum never exceeds the budget.

Only the standard library is used.  Invalid input raises ``TypeError`` for a
wrong type and ``ValueError`` for an out-of-range value; messages name the
offending field.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_REQUIRED_FIELDS = ("base_delay", "max_delay", "max_attempts")
_OPTIONAL_FIELDS = ("multiplier", "total_timeout", "seed")


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters for a backoff schedule.

    ``base_delay`` and ``max_delay`` are in seconds with
    ``0 <= base_delay <= max_delay``.  ``multiplier`` (at least 1) scales the
    previous delay to form the upper jitter bound.  ``max_attempts`` is the
    number of retries to schedule; zero yields an empty schedule.
    ``total_timeout`` optionally caps the cumulative delay.  ``seed`` makes the
    jitter reproducible.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 3.0
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _non_negative_number("base_delay", self.base_delay)
        cap = _non_negative_number("max_delay", self.max_delay)
        if base > cap:
            raise ValueError("base_delay must not exceed max_delay")
        multiplier = _non_negative_number("multiplier", self.multiplier)
        if multiplier < 1:
            raise ValueError("multiplier must be at least 1")
        attempts = _integer("max_attempts", self.max_attempts)
        if attempts < 0:
            raise ValueError("max_attempts must be non-negative")
        timeout = self.total_timeout
        if timeout is not None:
            timeout = _non_negative_number("total_timeout", timeout)
        seed = _integer("seed", self.seed)
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "total_timeout", timeout)
        object.__setattr__(self, "seed", seed)


@dataclass(frozen=True)
class BackoffStep:
    """One scheduled retry: 1-based ``attempt``, its ``delay`` and the ``cumulative`` total."""

    attempt: int
    delay: float
    cumulative: float


def policy_from_mapping(record: Mapping[str, Any]) -> BackoffPolicy:
    """Build a :class:`BackoffPolicy` from a mapping such as parsed JSON.

    ``base_delay``, ``max_delay`` and ``max_attempts`` are required;
    ``multiplier``, ``total_timeout`` and ``seed`` are optional.  Unknown keys
    are rejected so typos do not silently fall back to defaults.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _REQUIRED_FIELDS + _OPTIONAL_FIELDS)
    if unknown:
        raise ValueError(f"record has unknown fields: {', '.join(unknown)}")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise ValueError(f"record is missing fields: {', '.join(missing)}")
    return BackoffPolicy(**record)


def compute_schedule(policy: BackoffPolicy) -> tuple[BackoffStep, ...]:
    """Return the retry delays for ``policy`` ordered by attempt number."""
    if not isinstance(policy, BackoffPolicy):
        raise TypeError("policy must be a BackoffPolicy")
    rng = random.Random(policy.seed)
    steps: list[BackoffStep] = []
    previous = policy.base_delay
    cumulative = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        if policy.total_timeout is not None and cumulative >= policy.total_timeout:
            break
        upper = max(policy.base_delay, previous * policy.multiplier)
        delay = min(policy.max_delay, rng.uniform(policy.base_delay, upper))
        previous = delay
        if policy.total_timeout is not None and cumulative + delay >= policy.total_timeout:
            delay = policy.total_timeout - cumulative
            cumulative = policy.total_timeout
        else:
            cumulative += delay
        steps.append(BackoffStep(attempt=attempt, delay=delay, cumulative=cumulative))
    return tuple(steps)


def compute_delays(policy: BackoffPolicy) -> tuple[float, ...]:
    """Return only the delays of :func:`compute_schedule`, in attempt order."""
    return tuple(step.delay for step in compute_schedule(policy))


def _non_negative_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return float(value)


def _integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value
