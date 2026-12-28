"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_schedule`` turns a validated ``BackoffPolicy`` and an integer seed
into a ``BackoffSchedule``: the ordered retry delays (in seconds) to wait
before each retry attempt.

Each delay follows the decorrelated jitter scheme: it is drawn uniformly from
``[base_delay, previous_delay * multiplier]`` and then clamped to
``max_delay``.  The first delay is drawn relative to ``base_delay``.  With
``jitter=False`` the draw is replaced by its upper bound, giving plain capped
exponential backoff.  Draws come from a private ``random.Random(seed)``, so
the same policy and seed always yield an identical schedule.

When ``total_timeout`` is set, the cumulative delay never exceeds it: the
delay that would cross the budget is shortened to the remaining time and the
schedule stops there (``truncated`` is then true).

``policy_from_mapping`` builds a policy from a loosely typed record (for
example parsed JSON), rejecting unknown keys and wrongly typed values with
``BackoffConfigError``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields

__all__ = [
    "BackoffConfigError",
    "BackoffPolicy",
    "BackoffSchedule",
    "compute_schedule",
    "policy_from_mapping",
]


class BackoffConfigError(ValueError):
    """Raised when a backoff policy, record, or seed is invalid."""


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffConfigError(f"{name} must be a number")
    if not math.isfinite(value):
        raise BackoffConfigError(f"{name} must be finite")
    return float(value)


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffConfigError(f"{name} must be an integer")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters for a backoff schedule; all durations in seconds."""

    base_delay: float
    max_delay: float
    multiplier: float = 2.0
    max_attempts: int = 5
    total_timeout: float | None = None
    jitter: bool = True

    def __post_init__(self) -> None:
        base = _require_number("base_delay", self.base_delay)
        cap = _require_number("max_delay", self.max_delay)
        multiplier = _require_number("multiplier", self.multiplier)
        attempts = _require_int("max_attempts", self.max_attempts)
        if base <= 0:
            raise BackoffConfigError("base_delay must be positive")
        if cap < base:
            raise BackoffConfigError("max_delay must be >= base_delay")
        if multiplier < 1:
            raise BackoffConfigError("multiplier must be >= 1")
        if attempts < 0:
            raise BackoffConfigError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            timeout = _require_number("total_timeout", self.total_timeout)
            if timeout < 0:
                raise BackoffConfigError("total_timeout must be >= 0")
            object.__setattr__(self, "total_timeout", timeout)
        if not isinstance(self.jitter, bool):
            raise BackoffConfigError("jitter must be a boolean")
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "multiplier", multiplier)


@dataclass(frozen=True)
class BackoffSchedule:
    """Ordered retry delays produced for one policy and seed."""

    delays: tuple[float, ...]
    truncated: bool

    @property
    def total(self) -> float:
        return math.fsum(self.delays)


def compute_schedule(policy: BackoffPolicy, seed: int) -> BackoffSchedule:
    """Return the deterministic delay schedule for ``policy`` and ``seed``."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffConfigError("policy must be a BackoffPolicy")
    rng = random.Random(_require_int("seed", seed))
    budget = policy.total_timeout
    delays: list[float] = []
    elapsed = 0.0
    previous = policy.base_delay
    for _ in range(policy.max_attempts):
        upper = min(policy.max_delay, previous * policy.multiplier)
        delay = rng.uniform(policy.base_delay, upper) if policy.jitter else upper
        delay = min(policy.max_delay, delay)
        if budget is not None and elapsed + delay > budget:
            remaining = budget - elapsed
            if remaining > 0:
                delays.append(remaining)
            return BackoffSchedule(tuple(delays), truncated=True)
        delays.append(delay)
        elapsed += delay
        previous = delay
    return BackoffSchedule(tuple(delays), truncated=False)


_POLICY_FIELDS = tuple(f.name for f in fields(BackoffPolicy))
_REQUIRED_FIELDS = ("base_delay", "max_delay")


def policy_from_mapping(record: Mapping[str, object]) -> BackoffPolicy:
    """Build a ``BackoffPolicy`` from a record such as parsed JSON."""
    if not isinstance(record, Mapping):
        raise BackoffConfigError("record must be a mapping")
    unknown = sorted(str(key) for key in record if key not in _POLICY_FIELDS)
    if unknown:
        raise BackoffConfigError(f"unknown policy keys: {', '.join(unknown)}")
    missing = [key for key in _REQUIRED_FIELDS if key not in record]
    if missing:
        raise BackoffConfigError(f"missing policy keys: {', '.join(missing)}")
    return BackoffPolicy(**record)  # type: ignore[arg-type]
