"""Sliding-window retry budget tracking with deterministic circuit transitions.

``RetryBudgetTracker`` records attempt events per service.  Each event carries
a monotonic timestamp (in seconds) and a flag saying whether the attempt was a
retry.  Over a sliding window of ``window_seconds`` the tracker computes the
retry ratio (retries / attempts) and compares it with the service's error
budget (the maximum tolerated retry ratio).

Circuit state is derived deterministically from the window contents:

* the circuit is ``"open"`` when the window holds at least ``min_attempts``
  attempts and its retry ratio is strictly greater than the budget;
* otherwise it is ``"closed"``.

Events must be recorded with non-decreasing timestamps per service.  Nothing
here reads the clock, so results are reproducible.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    return stripped


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise ValueError(f"{name} must be finite")
    return result


def _require_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Per-service budget: the tolerated retry ratio over a sliding window.

    ``budget_ratio`` is in ``[0, 1]``; ``window_seconds`` is positive;
    ``min_attempts`` is the minimum number of attempts in the window before the
    circuit may open.
    """

    service: str
    budget_ratio: float
    window_seconds: float
    min_attempts: int = 1

    def __post_init__(self) -> None:
        service = _require_str("service", self.service)
        ratio = _require_number("budget_ratio", self.budget_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("budget_ratio must be within [0, 1]")
        window = _require_number("window_seconds", self.window_seconds)
        if window <= 0.0:
            raise ValueError("window_seconds must be positive")
        min_attempts = _require_positive_int("min_attempts", self.min_attempts)
        object.__setattr__(self, "service", service)
        object.__setattr__(self, "budget_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "min_attempts", min_attempts)


@dataclass(frozen=True)
class AttemptEvent:
    """A single attempt observed at ``timestamp`` (seconds)."""

    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        ts = _require_number("timestamp", self.timestamp)
        if ts < 0.0:
            raise ValueError("timestamp must be non-negative")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")
        object.__setattr__(self, "timestamp", ts)


@dataclass(frozen=True)
class BudgetStatus:
    """Snapshot of a service's retry budget at ``now``.

    ``retry_ratio`` is ``0.0`` when the window is empty.  ``budget_remaining``
    is ``budget_ratio - retry_ratio`` clamped at zero.
    """

    service: str
    now: float
    attempts: int
    retries: int
    retry_ratio: float
    budget_ratio: float
    budget_remaining: float
    circuit: str

    @property
    def circuit_open(self) -> bool:
        return self.circuit == CIRCUIT_OPEN


@dataclass
class _ServiceState:
    policy: RetryBudgetPolicy
    events: list[AttemptEvent] = field(default_factory=list)


class RetryBudgetTracker:
    """Track retry ratios per service against their configured budgets."""

    def __init__(self) -> None:
        self._services: dict[str, _ServiceState] = {}

    def register(self, policy: RetryBudgetPolicy) -> None:
        """Register a policy; re-registering a service is an error."""
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError("policy must be a RetryBudgetPolicy")
        if policy.service in self._services:
            raise ValueError(f"service already registered: {policy.service}")
        self._services[policy.service] = _ServiceState(policy=policy)

    def services(self) -> tuple[str, ...]:
        """Return registered service names in sorted order."""
        return tuple(sorted(self._services))

    def _state(self, service: str) -> _ServiceState:
        name = _require_str("service", service)
        try:
            return self._services[name]
        except KeyError:
            raise KeyError(f"unknown service: {name}") from None

    def record(self, service: str, timestamp: float, *, is_retry: bool) -> None:
        """Record an attempt for ``service``.

        Timestamps must be non-decreasing per service.
        """
        state = self._state(service)
        event = AttemptEvent(timestamp=timestamp, is_retry=is_retry)
        if state.events and event.timestamp < state.events[-1].timestamp:
            raise ValueError("timestamps must be non-decreasing per service")
        state.events.append(event)

    def record_many(self, service: str, events: Iterable[Mapping[str, object]]) -> None:
        """Record several ``{"timestamp": ..., "is_retry": ...}`` mappings in order."""
        for index, item in enumerate(events):
            if not isinstance(item, Mapping):
                raise TypeError(f"event {index} must be a mapping")
            if "timestamp" not in item or "is_retry" not in item:
                raise ValueError(f"event {index} needs timestamp and is_retry")
            self.record(service, item["timestamp"], is_retry=item["is_retry"])  # type: ignore[arg-type]

    def status(self, service: str, now: float) -> BudgetStatus:
        """Return the budget status for ``service`` as of ``now``."""
        state = self._state(service)
        now_value = _require_number("now", now)
        if now_value < 0.0:
            raise ValueError("now must be non-negative")
        policy = state.policy
        cutoff = now_value - policy.window_seconds
        in_window = [e for e in state.events if cutoff < e.timestamp <= now_value]
        attempts = len(in_window)
        retries = sum(1 for e in in_window if e.is_retry)
        ratio = retries / attempts if attempts else 0.0
        open_circuit = attempts >= policy.min_attempts and ratio > policy.budget_ratio
        return BudgetStatus(
            service=policy.service,
            now=now_value,
            attempts=attempts,
            retries=retries,
            retry_ratio=ratio,
            budget_ratio=policy.budget_ratio,
            budget_remaining=max(policy.budget_ratio - ratio, 0.0),
            circuit=CIRCUIT_OPEN if open_circuit else CIRCUIT_CLOSED,
        )

    def snapshot(self, now: float) -> tuple[BudgetStatus, ...]:
        """Return statuses for every registered service, sorted by name."""
        return tuple(self.status(name, now) for name in self.services())
