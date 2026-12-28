"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

A :class:`BackoffPolicy` describes a retry schedule and :func:`compute_schedule`
turns it into an ordered tuple of :class:`BackoffStep` values, one per retry.

Delays follow the "decorrelated jitter" recurrence::

    delay[0] = base_delay
    delay[n] = min(max_delay, uniform(base_delay, delay[n - 1] * multiplier))

where ``uniform`` draws from a :class:`random.Random` seeded with
``policy.seed``, so the same policy always yields the same schedule.  When
``total_timeout`` is set the cumulative delay never exceeds it: the step that
would cross the budget is shortened to the remaining time and the schedule
ends there.

Invalid policies raise :class:`BackoffError`.  The module uses only the
standard library.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields


class BackoffError(ValueError):
    """Raised for malformed backoff policies or policy records."""


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise BackoffError(f"{name} must be finite, got {value!r}")
    return float(value)


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffError(f"{name} must be an integer, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters of a bounded, jittered exponential backoff schedule.

    ``base_delay`` and ``max_delay`` are in seconds, with
    ``0 < base_delay <= max_delay``.  ``multiplier`` must be at least ``1``.
    ``max_attempts`` is the number of retries to schedule (``0`` yields an
    empty schedule).  ``total_timeout``, when not ``None``, caps the sum of all
    delays and must be positive.  ``seed`` makes the jitter reproducible.
    """

    base_delay: float
    max_delay: float
    multiplier: float = 3.0
    max_attempts: int = 5
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base_delay = _check_number("base_delay", self.base_delay)
        max_delay = _check_number("max_delay", self.max_delay)
        multiplier = _check_number("multiplier", self.multiplier)
        max_attempts = _check_int("max_attempts", self.max_attempts)
        seed = _check_int("seed", self.seed)
        if base_delay <= 0:
            raise BackoffError(f"base_delay must be positive, got {base_delay!r}")
        if max_delay < base_delay:
            raise BackoffError(f"max_delay ({max_delay!r}) must be >= base_delay ({base_delay!r})")
        if multiplier < 1:
            raise BackoffError(f"multiplier must be >= 1, got {multiplier!r}")
        if max_attempts < 0:
            raise BackoffError(f"max_attempts must be >= 0, got {max_attempts!r}")
        if self.total_timeout is not None:
            total_timeout = _check_number("total_timeout", self.total_timeout)
            if total_timeout <= 0:
                raise BackoffError(f"total_timeout must be positive, got {total_timeout!r}")
            object.__setattr__(self, "total_timeout", total_timeout)
        object.__setattr__(self, "base_delay", base_delay)
        object.__setattr__(self, "max_delay", max_delay)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "max_attempts", max_attempts)
        object.__setattr__(self, "seed", seed)

    @classmethod
    def from_mapping(cls, record: Mapping[str, object]) -> BackoffPolicy:
        """Build a policy from a mapping such as a parsed JSON object.

        ``base_delay`` and ``max_delay`` are required; unknown keys are
        rejected so typos do not silently fall back to defaults.
        """
        if not isinstance(record, Mapping):
            raise BackoffError(f"policy record must be a mapping, got {type(record).__name__}")
        known = {field.name for field in fields(cls)}
        unknown = sorted(str(key) for key in record if key not in known)
        if unknown:
            raise BackoffError(f"unknown policy keys: {', '.join(unknown)}")
        missing = [name for name in ("base_delay", "max_delay") if name not in record]
        if missing:
            raise BackoffError(f"missing policy keys: {', '.join(missing)}")
        return cls(**record)  # type: ignore[arg-type]


@dataclass(frozen=True)
class BackoffStep:
    """One scheduled retry: wait ``delay`` seconds before attempt ``attempt``.

    ``attempt`` counts retries from ``1`` and ``elapsed`` is the cumulative
    delay up to and including this step.
    """

    attempt: int
    delay: float
    elapsed: float


def compute_schedule(policy: BackoffPolicy) -> tuple[BackoffStep, ...]:
    """Return the deterministic retry schedule for ``policy``, ordered by attempt."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffError(f"policy must be a BackoffPolicy, got {type(policy).__name__}")
    rng = random.Random(policy.seed)
    steps: list[BackoffStep] = []
    elapsed = 0.0
    previous = policy.base_delay
    for attempt in range(1, policy.max_attempts + 1):
        if attempt == 1:
            delay = policy.base_delay
        else:
            delay = min(policy.max_delay, rng.uniform(policy.base_delay, previous * policy.multiplier))
        previous = delay
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - elapsed
            if delay >= remaining:
                steps.append(BackoffStep(attempt, remaining, policy.total_timeout))
                break
        elapsed += delay
        steps.append(BackoffStep(attempt, delay, elapsed))
    return tuple(steps)


def compute_delays(policy: BackoffPolicy) -> tuple[float, ...]:
    """Return just the delays of :func:`compute_schedule`, in attempt order."""
    return tuple(step.delay for step in compute_schedule(policy))
