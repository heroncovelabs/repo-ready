"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_backoff_schedule`` turns a ``BackoffPolicy`` into an ordered tuple of
``BackoffStep`` records using "decorrelated jitter": each delay is drawn
uniformly from ``[base_delay, previous_delay * multiplier]`` and capped at
``max_delay``, so the upper bound grows exponentially while consecutive
delays stay decorrelated. The draw uses ``random.Random(seed)``, so the same
policy always yields the same schedule.

An optional ``total_timeout`` caps the cumulative delay: the last step is
truncated to fit the remaining budget and no step is emitted once the budget
is spent. Delays and elapsed totals are rounded to microseconds so that the
output is stable and free of floating-point noise.

``policy_from_mapping`` builds a policy from an untrusted record (for example
parsed JSON), rejecting unknown keys and wrongly typed values.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields

DECIMALS = 6


class BackoffJitterError(ValueError):
    """Raised when a backoff policy or record is invalid."""


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffJitterError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise BackoffJitterError(f"{name} must be finite, got {value!r}")
    return float(value)


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffJitterError(f"{name} must be an integer, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Parameters of a backoff schedule; validated and normalised on creation."""

    base_delay: float = 0.1
    max_delay: float = 10.0
    multiplier: float = 3.0
    max_attempts: int = 5
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base_delay = _require_number("base_delay", self.base_delay)
        max_delay = _require_number("max_delay", self.max_delay)
        multiplier = _require_number("multiplier", self.multiplier)
        max_attempts = _require_int("max_attempts", self.max_attempts)
        seed = _require_int("seed", self.seed)
        if base_delay <= 0:
            raise BackoffJitterError(f"base_delay must be > 0, got {base_delay!r}")
        if max_delay < base_delay:
            raise BackoffJitterError(f"max_delay must be >= base_delay, got {max_delay!r} < {base_delay!r}")
        if multiplier < 1:
            raise BackoffJitterError(f"multiplier must be >= 1, got {multiplier!r}")
        if max_attempts < 0:
            raise BackoffJitterError(f"max_attempts must be >= 0, got {max_attempts!r}")
        total_timeout = None
        if self.total_timeout is not None:
            total_timeout = _require_number("total_timeout", self.total_timeout)
            if total_timeout < 0:
                raise BackoffJitterError(f"total_timeout must be >= 0, got {total_timeout!r}")
        object.__setattr__(self, "base_delay", base_delay)
        object.__setattr__(self, "max_delay", max_delay)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "max_attempts", max_attempts)
        object.__setattr__(self, "total_timeout", total_timeout)
        object.__setattr__(self, "seed", seed)


@dataclass(frozen=True)
class BackoffStep:
    """One retry wait: ``attempt`` is 1-based, ``elapsed`` includes ``delay``."""

    attempt: int
    delay: float
    elapsed: float


POLICY_FIELDS: tuple[str, ...] = tuple(field.name for field in fields(BackoffPolicy))


def policy_from_mapping(record: Mapping[str, object]) -> BackoffPolicy:
    """Build a policy from ``record``; missing keys take the defaults."""
    if not isinstance(record, Mapping):
        raise BackoffJitterError(f"record must be a mapping, got {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise BackoffJitterError(f"record keys must be strings, got {key!r}")
    unknown = sorted(set(record) - set(POLICY_FIELDS))
    if unknown:
        raise BackoffJitterError(f"unknown policy keys: {', '.join(unknown)}")
    return BackoffPolicy(**record)  # type: ignore[arg-type]


def compute_backoff_schedule(policy: BackoffPolicy) -> tuple[BackoffStep, ...]:
    """Return the delays for ``policy`` in attempt order."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffJitterError(f"policy must be a BackoffPolicy, got {type(policy).__name__}")
    rng = random.Random(policy.seed)
    steps: list[BackoffStep] = []
    previous = policy.base_delay
    elapsed = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        drawn = rng.uniform(policy.base_delay, previous * policy.multiplier)
        delay = round(min(policy.max_delay, drawn), DECIMALS)
        previous = delay
        if policy.total_timeout is not None:
            remaining = round(policy.total_timeout - elapsed, DECIMALS)
            if remaining <= 0:
                break
            delay = min(delay, remaining)
        elapsed = round(elapsed + delay, DECIMALS)
        steps.append(BackoffStep(attempt=attempt, delay=delay, elapsed=elapsed))
    return tuple(steps)
