"""Deterministic consecutive-miss circuit breaker with half-open probe recovery.

A :class:`CircuitBreaker` guards calls to a flaky dependency, for example a
fetch from a public repo or a private repo during a Graded run.  It has three
states:

* ``closed``: calls are allowed.  ``failure_threshold`` consecutive misses
  trip the breaker; any hit resets the miss counter.
* ``open``: calls are rejected until ``recovery_timeout`` has elapsed.
* ``half_open``: up to ``probe_limit`` probe calls are admitted.  A single
  miss re-opens the breaker; ``success_threshold`` hits close it.

The breaker never reads a clock.  Every method that depends on time takes an
explicit ``now`` value, so behaviour is fully deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class CircuitBreakerError(ValueError):
    """Raised for invalid configuration or invalid input."""


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class CircuitSnapshot:
    """Immutable view of the breaker at one instant."""

    state: CircuitState
    consecutive_misses: int
    half_open_hits: int
    probes_in_flight: int
    opened_at: float | None


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CircuitBreakerError(f"{name} must be an int")
    if value < 1:
        raise CircuitBreakerError(f"{name} must be >= 1")
    return value


def _check_time(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CircuitBreakerError(f"{name} must be a number")
    if not math.isfinite(value):
        raise CircuitBreakerError(f"{name} must be finite")
    return float(value)


class CircuitBreaker:
    """Consecutive-miss circuit breaker with half-open probe recovery."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        success_threshold: int = 1,
        probe_limit: int = 1,
    ) -> None:
        self.failure_threshold = _check_int("failure_threshold", failure_threshold)
        timeout = _check_time("recovery_timeout", recovery_timeout)
        if timeout < 0:
            raise CircuitBreakerError("recovery_timeout must be >= 0")
        self.recovery_timeout = timeout
        self.success_threshold = _check_int("success_threshold", success_threshold)
        self.probe_limit = _check_int("probe_limit", probe_limit)
        if self.probe_limit < self.success_threshold:
            raise CircuitBreakerError("probe_limit must be >= success_threshold")
        self._state = CircuitState.CLOSED
        self._misses = 0
        self._half_open_hits = 0
        self._probes = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        return self._state

    def snapshot(self) -> CircuitSnapshot:
        return CircuitSnapshot(
            self._state,
            self._misses,
            self._half_open_hits,
            self._probes,
            self._opened_at,
        )

    def _advance(self, now: float) -> None:
        if self._state is CircuitState.OPEN and self._opened_at is not None:
            if now - self._opened_at >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_hits = 0
                self._probes = 0

    def _open(self, now: float) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = now
        self._half_open_hits = 0
        self._probes = 0

    def current_state(self, now: float) -> CircuitState:
        """Return the state at ``now``, moving open to half-open if due."""
        self._advance(_check_time("now", now))
        return self._state

    def allow(self, now: float) -> bool:
        """Ask permission for one call; admitted half-open calls are probes."""
        t = _check_time("now", now)
        self._advance(t)
        if self._state is CircuitState.CLOSED:
            return True
        if self._state is CircuitState.OPEN:
            return False
        if self._probes < self.probe_limit:
            self._probes += 1
            return True
        return False

    def record_success(self, now: float) -> CircuitState:
        """Record a hit for a call that was allowed."""
        t = _check_time("now", now)
        self._advance(t)
        if self._state is CircuitState.CLOSED:
            self._misses = 0
        elif self._state is CircuitState.HALF_OPEN:
            if self._probes > 0:
                self._probes -= 1
            self._half_open_hits += 1
            if self._half_open_hits >= self.success_threshold:
                self.reset()
        return self._state

    def record_failure(self, now: float) -> CircuitState:
        """Record a miss for a call that was allowed."""
        t = _check_time("now", now)
        self._advance(t)
        if self._state is CircuitState.CLOSED:
            self._misses += 1
            if self._misses >= self.failure_threshold:
                self._open(t)
        elif self._state is CircuitState.HALF_OPEN:
            self._open(t)
        return self._state

    def reset(self) -> None:
        """Return to the closed state with all counters cleared."""
        self._state = CircuitState.CLOSED
        self._misses = 0
        self._half_open_hits = 0
        self._probes = 0
        self._opened_at = None
