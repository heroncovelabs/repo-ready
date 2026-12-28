"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

Variant d28c-212. Stdlib only.

A :class:`BackoffPolicy` describes how retry delays grow; :func:`compute_schedule`
turns it into an ordered tuple of :class:`BackoffStep` values. Every delay is
capped by ``max_delay`` and the running total never exceeds ``total_timeout``.
Jitter is drawn from a ``random.Random`` seeded by the policy, so identical
policies always yield identical schedules.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

JITTER_NONE = "none"
JITTER_DECORRELATED = "decorrelated"
JITTER_MODES = (JITTER_NONE, JITTER_DECORRELATED)

_REQUIRED_KEYS = ("base_delay", "max_delay", "max_attempts")
_OPTIONAL_KEYS = ("multiplier", "total_timeout", "jitter", "seed")


class BackoffError(ValueError):
    """Raised when a backoff policy or record is invalid."""


@dataclass(frozen=True)
class BackoffStep:
    """One retry: its 1-based attempt number, delay and cumulative delay (seconds)."""

    attempt: int
    delay: float
    cumulative: float


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated backoff parameters (all durations in seconds)."""

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 2.0
    total_timeout: float | None = None
    jitter: str = JITTER_DECORRELATED
    seed: int = 0

    def __post_init__(self) -> None:
        _check_number("base_delay", self.base_delay)
        _check_number("max_delay", self.max_delay)
        _check_number("multiplier", self.multiplier)
        if self.base_delay <= 0:
            raise BackoffError("base_delay must be > 0")
        if self.max_delay < self.base_delay:
            raise BackoffError("max_delay must be >= base_delay")
        if self.multiplier < 1:
            raise BackoffError("multiplier must be >= 1")
        _check_int("max_attempts", self.max_attempts)
        if self.max_attempts < 0:
            raise BackoffError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            _check_number("total_timeout", self.total_timeout)
            if self.total_timeout < 0:
                raise BackoffError("total_timeout must be >= 0")
        if self.jitter not in JITTER_MODES:
            raise BackoffError(f"jitter must be one of {JITTER_MODES}, got {self.jitter!r}")
        _check_int("seed", self.seed)


def _check_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise BackoffError(f"{name} must be finite")


def _check_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffError(f"{name} must be an int, got {type(value).__name__}")


def parse_policy(record: Mapping[str, Any]) -> BackoffPolicy:
    """Build a policy from a mapping, rejecting missing or unknown keys."""
    if not isinstance(record, Mapping):
        raise BackoffError(f"record must be a mapping, got {type(record).__name__}")
    missing = [key for key in _REQUIRED_KEYS if key not in record]
    if missing:
        raise BackoffError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in record if key not in _REQUIRED_KEYS + _OPTIONAL_KEYS)
    if unknown:
        raise BackoffError(f"record has unknown keys: {', '.join(unknown)}")
    return BackoffPolicy(**record)


def _raw_delays(policy: BackoffPolicy) -> list[float]:
    if policy.jitter == JITTER_NONE:
        delays = []
        delay = float(policy.base_delay)
        for _ in range(policy.max_attempts):
            delays.append(delay)
            delay = float(min(policy.max_delay, delay * policy.multiplier))
        return delays

    # Decorrelated jitter: each delay is drawn between base_delay and
    # multiplier times the previous delay, then capped at max_delay.
    rng = random.Random(policy.seed)
    delays = []
    previous = policy.base_delay
    for _ in range(policy.max_attempts):
        upper = previous * policy.multiplier
        previous = float(min(policy.max_delay, rng.uniform(policy.base_delay, upper)))
        delays.append(previous)
    return delays


def compute_schedule(policy: BackoffPolicy) -> tuple[BackoffStep, ...]:
    """Return the ordered retry schedule for ``policy``.

    The schedule stops early once ``total_timeout`` is reached; the final step
    is truncated so the cumulative delay equals the timeout exactly.
    """
    steps: list[BackoffStep] = []
    cumulative = 0.0
    for attempt, delay in enumerate(_raw_delays(policy), start=1):
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - cumulative
            if remaining <= 0:
                break
            if delay >= remaining:
                steps.append(BackoffStep(attempt, remaining, float(policy.total_timeout)))
                break
        cumulative += delay
        steps.append(BackoffStep(attempt, delay, cumulative))
    return tuple(steps)


def compute_delays(policy: BackoffPolicy) -> tuple[float, ...]:
    """Return just the delays of :func:`compute_schedule`."""
    return tuple(step.delay for step in compute_schedule(policy))
