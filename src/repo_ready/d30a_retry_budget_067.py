"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library (variant d30a-067).  A :class:`RetryBudgetTracker` holds
one :class:`RetryBudgetConfig` per service and receives
:class:`CallObservation` records (one per attempt, flagged as a retry or not).
For each service it keeps the attempts whose timestamps lie in the half-open
window ``(now - window_seconds, now]`` and computes the retry ratio
``retries / attempts`` over that window.

Circuit state machine (per service, driven only by the injected timestamps):

- ``closed``: attempts flow.  Once the window holds at least ``min_calls``
  attempts and ``retries > max_retry_ratio * attempts`` the circuit opens.
- ``open``: retries are refused.  Attempts are still counted.  After
  ``cooldown_seconds`` have elapsed since opening, the circuit becomes
  ``half_open``.
- ``half_open``: the next observation decides.  A non-retry attempt closes the
  circuit and clears the window; a retry re-opens it at that timestamp.

Timestamps must be finite and non-decreasing per service; a clock regression
raises :class:`ValueError` rather than producing an order-dependent result.
Snapshots are returned sorted by service name.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "BudgetSnapshot",
    "CallObservation",
    "CircuitState",
    "RetryBudgetConfig",
    "RetryBudgetTracker",
]


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be a finite float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _service_name(value: object, name: str = "service") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class RetryBudgetConfig:
    """Budget for one service.

    ``window_seconds`` must be > 0, ``max_retry_ratio`` within [0, 1],
    ``min_calls`` >= 1 and ``cooldown_seconds`` >= 0.
    """

    service: str
    window_seconds: float
    max_retry_ratio: float
    min_calls: int = 1
    cooldown_seconds: float = 30.0

    def __post_init__(self) -> None:
        _service_name(self.service)
        window = _finite_float(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be > 0")
        ratio = _finite_float(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        if isinstance(self.min_calls, bool) or not isinstance(self.min_calls, int):
            raise TypeError("min_calls must be an int")
        if self.min_calls < 1:
            raise ValueError("min_calls must be >= 1")
        cooldown = _finite_float(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0:
            raise ValueError("cooldown_seconds must be >= 0")
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class CallObservation:
    """One attempt against ``service`` at ``timestamp``; ``is_retry`` marks retries."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _service_name(self.service)
        object.__setattr__(self, "timestamp", _finite_float(self.timestamp, "timestamp"))
        _flag(self.is_retry, "is_retry")


@dataclass(frozen=True)
class BudgetSnapshot:
    """State of one service at a given time."""

    service: str
    state: CircuitState
    window_attempts: int
    window_retries: int
    retry_ratio: float
    allowed_retries: int
    opened_at: float | None


@dataclass
class _ServiceState:
    config: RetryBudgetConfig
    events: deque = field(default_factory=deque)  # (timestamp, is_retry)
    state: CircuitState = CircuitState.CLOSED
    opened_at: float | None = None
    last_time: float | None = None


class RetryBudgetTracker:
    """Track retry ratios and circuit state for a fixed set of services."""

    def __init__(self, configs: Iterable[RetryBudgetConfig]) -> None:
        if isinstance(configs, (str, bytes, Mapping)) or not isinstance(configs, Iterable):
            raise TypeError("configs must be an iterable of RetryBudgetConfig")
        self._services: dict[str, _ServiceState] = {}
        for config in configs:
            if not isinstance(config, RetryBudgetConfig):
                raise TypeError("configs must contain only RetryBudgetConfig items")
            if config.service in self._services:
                raise ValueError(f"duplicate config for service {config.service!r}")
            self._services[config.service] = _ServiceState(config=config)

    def _get(self, service: object) -> _ServiceState:
        name = _service_name(service)
        try:
            return self._services[name]
        except KeyError:
            raise ValueError(f"unknown service {name!r}") from None

    def _check_time(self, entry: _ServiceState, now: float) -> None:
        if entry.last_time is not None and now < entry.last_time:
            raise ValueError(
                f"time went backwards for {entry.config.service!r}: "
                f"{now!r} < {entry.last_time!r}"
            )

    @staticmethod
    def _evict(entry: _ServiceState, now: float) -> None:
        cutoff = now - entry.config.window_seconds
        while entry.events and entry.events[0][0] <= cutoff:
            entry.events.popleft()

    @staticmethod
    def _advance(entry: _ServiceState, now: float) -> None:
        if entry.state is CircuitState.OPEN and entry.opened_at is not None:
            if now >= entry.opened_at + entry.config.cooldown_seconds:
                entry.state = CircuitState.HALF_OPEN

    def _prepare(self, service: object, now: float) -> _ServiceState:
        entry = self._get(service)
        self._check_time(entry, now)
        entry.last_time = now
        self._advance(entry, now)
        self._evict(entry, now)
        return entry

    @staticmethod
    def _totals(entry: _ServiceState) -> tuple[int, int]:
        attempts = len(entry.events)
        retries = sum(1 for _, is_retry in entry.events if is_retry)
        return attempts, retries

    def record(self, observation: CallObservation) -> CircuitState:
        """Record one attempt and return the circuit state afterwards."""
        if not isinstance(observation, CallObservation):
            raise TypeError("observation must be a CallObservation")
        entry = self._prepare(observation.service, observation.timestamp)
        now = observation.timestamp
        if entry.state is CircuitState.HALF_OPEN:
            if observation.is_retry:
                entry.state = CircuitState.OPEN
                entry.opened_at = now
            else:
                entry.state = CircuitState.CLOSED
                entry.opened_at = None
                entry.events.clear()
        entry.events.append((now, observation.is_retry))
        if entry.state is CircuitState.CLOSED:
            attempts, retries = self._totals(entry)
            if attempts >= entry.config.min_calls and retries > entry.config.max_retry_ratio * attempts:
                entry.state = CircuitState.OPEN
                entry.opened_at = now
        return entry.state

    def record_many(self, observations: Iterable[CallObservation]) -> CircuitState | None:
        """Record observations in the order given; return the last state (None if empty)."""
        if isinstance(observations, (str, bytes, Mapping)) or not isinstance(observations, Iterable):
            raise TypeError("observations must be an iterable of CallObservation")
        last: CircuitState | None = None
        for observation in observations:
            last = self.record(observation)
        return last

    def may_retry(self, service: str, now: float) -> bool:
        """Return whether a retry against ``service`` is allowed at ``now``."""
        entry = self._prepare(service, _finite_float(now, "now"))
        return entry.state is not CircuitState.OPEN

    def snapshot(self, service: str, now: float) -> BudgetSnapshot:
        """Return the state of ``service`` at ``now``."""
        entry = self._prepare(service, _finite_float(now, "now"))
        attempts, retries = self._totals(entry)
        ratio = retries / attempts if attempts else 0.0
        allowed = math.floor(entry.config.max_retry_ratio * attempts) - retries
        return BudgetSnapshot(
            service=entry.config.service,
            state=entry.state,
            window_attempts=attempts,
            window_retries=retries,
            retry_ratio=ratio,
            allowed_retries=allowed,
            opened_at=entry.opened_at,
        )

    def snapshots(self, now: float) -> tuple[BudgetSnapshot, ...]:
        """Return snapshots of every service at ``now``, sorted by service name."""
        moment = _finite_float(now, "now")
        return tuple(self.snapshot(name, moment) for name in sorted(self._services))
