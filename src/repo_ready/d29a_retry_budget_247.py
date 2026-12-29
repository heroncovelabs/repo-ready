"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant d29a-247.  Pure standard library, no clock access: every time value is
supplied by the caller in seconds, so results are reproducible.

Each service gets an :class:`ErrorBudget` that caps the fraction of its
attempts that may be retries within a sliding window of ``window_seconds``.
Attempts are fed to :class:`RetryBudgetTracker` as :class:`RetryEvent` records.
The circuit for a service moves through three states:

- ``closed``: normal operation.  Once the window holds at least
  ``min_requests`` attempts and the retry ratio exceeds ``max_retry_ratio``,
  the circuit opens at the timestamp of the event that crossed the limit.
- ``open``: retries are being shed.  After ``cooldown_seconds`` have elapsed
  the circuit is reported as ``half_open``.
- ``half_open``: the next recorded attempt is a probe.  A first attempt
  (``is_retry=False``) closes the circuit and clears the window; a retry
  re-opens it at the probe timestamp.

Timestamps must be non-decreasing per service; an earlier one raises
:class:`ValueError`.  Snapshots are returned sorted by service name.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CLOSED",
    "HALF_OPEN",
    "OPEN",
    "STATES",
    "ErrorBudget",
    "RetryBudgetTracker",
    "RetryEvent",
    "Snapshot",
]

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"

#: Circuit states, in the order they are usually reasoned about.
STATES = (CLOSED, OPEN, HALF_OPEN)

# Integers above this are rejected so that every numeric input converts to a
# float exactly and no OverflowError can escape from arithmetic.
_MAX_ABS_NUMBER = 2**53


def _check_str(name: str, value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers, NaN, inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    if isinstance(value, int):
        if abs(value) > _MAX_ABS_NUMBER:
            raise ValueError(f"{name} is too large: {value}")
        return float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class ErrorBudget:
    """Retry allowance for one service.

    ``max_retry_ratio`` is the largest permitted share of retries among the
    attempts in the last ``window_seconds``.  The circuit opens only once the
    window holds at least ``min_requests`` attempts.  ``cooldown_seconds`` is
    how long an open circuit waits before it allows a probe.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int
    cooldown_seconds: float

    def __post_init__(self) -> None:
        _check_str("service", self.service)
        ratio = _check_real("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio}")
        window = _check_real("window_seconds", self.window_seconds)
        if window <= 0.0:
            raise ValueError(f"window_seconds must be > 0, got {window}")
        _check_int("min_requests", self.min_requests, 1)
        cooldown = _check_real("cooldown_seconds", self.cooldown_seconds)
        if cooldown < 0.0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown}")
        # Store the validated floats so later arithmetic never sees a raw int.
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RetryEvent:
    """One attempt against ``service`` at ``timestamp`` seconds.

    ``is_retry`` is ``True`` when the attempt was a retry of an earlier one.
    """

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_str("service", self.service)
        ts = _check_real("timestamp", self.timestamp)
        if ts < 0.0:
            raise ValueError(f"timestamp must be >= 0, got {ts}")
        if type(self.is_retry) is not bool:
            raise TypeError(
                f"is_retry must be a bool, not {type(self.is_retry).__name__}"
            )
        object.__setattr__(self, "timestamp", ts)


@dataclass(frozen=True)
class Snapshot:
    """Point-in-time view of one service's budget and circuit."""

    service: str
    state: str
    requests: int
    retries: int
    retry_ratio: float | None
    remaining_budget: float
    opened_at: float | None


@dataclass
class _ServiceState:
    budget: ErrorBudget
    window: deque[tuple[float, bool]] = field(default_factory=deque)
    state: str = CLOSED
    opened_at: float | None = None
    clock: float | None = None
    retries: int = 0

    def advance(self, now: float) -> None:
        """Drop window entries at or before ``now - window_seconds``."""
        cutoff = now - self.budget.window_seconds
        while self.window and self.window[0][0] <= cutoff:
            _, was_retry = self.window.popleft()
            if was_retry:
                self.retries -= 1
        self.clock = now

    def effective_state(self, now: float) -> str:
        if (
            self.state == OPEN
            and self.opened_at is not None
            and now >= self.opened_at + self.budget.cooldown_seconds
        ):
            return HALF_OPEN
        return self.state

    def _push(self, ts: float, is_retry: bool) -> None:
        self.window.append((ts, is_retry))
        if is_retry:
            self.retries += 1

    def _reset_window(self) -> None:
        self.window.clear()
        self.retries = 0

    def ratio(self) -> float | None:
        if not self.window:
            return None
        return self.retries / len(self.window)

    def snapshot(self, now: float) -> Snapshot:
        requests = len(self.window)
        ratio = self.ratio()
        remaining = self.budget.max_retry_ratio * requests - self.retries
        return Snapshot(
            service=self.budget.service,
            state=self.effective_state(now),
            requests=requests,
            retries=self.retries,
            retry_ratio=ratio,
            remaining_budget=remaining,
            opened_at=self.opened_at,
        )


class RetryBudgetTracker:
    """Track retry ratios and circuit state for a set of services."""

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ErrorBudget")
        self._services: dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError(
                    f"budgets must contain ErrorBudget, not {type(budget).__name__}"
                )
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget)

    def _get(self, service: object) -> _ServiceState:
        name = _check_str("service", service)
        try:
            return self._services[name]
        except KeyError:
            raise ValueError(f"unknown service {name!r}") from None

    def _check_time(self, state: _ServiceState, ts: float, label: str) -> None:
        if state.clock is not None and ts < state.clock:
            raise ValueError(
                f"{label} {ts} is earlier than last seen time {state.clock} "
                f"for service {state.budget.service!r}"
            )

    def record(self, event: RetryEvent) -> Snapshot:
        """Record one attempt and return the service snapshot after it."""
        if not isinstance(event, RetryEvent):
            raise TypeError(f"event must be a RetryEvent, not {type(event).__name__}")
        state = self._get(event.service)
        self._check_time(state, event.timestamp, "event timestamp")
        ts = event.timestamp
        state.advance(ts)

        if state.effective_state(ts) == HALF_OPEN:
            # The first attempt after cooldown is the probe.
            if event.is_retry:
                state.state = OPEN
                state.opened_at = ts
                state._push(ts, True)
            else:
                state.state = CLOSED
                state.opened_at = None
                state._reset_window()
                state._push(ts, False)
            return state.snapshot(ts)

        state._push(ts, event.is_retry)
        if state.state == CLOSED:
            ratio = state.ratio()
            if (
                len(state.window) >= state.budget.min_requests
                and ratio is not None
                and ratio > state.budget.max_retry_ratio
            ):
                state.state = OPEN
                state.opened_at = ts
        return state.snapshot(ts)

    def snapshot(self, service: str, now: float) -> Snapshot:
        """Return the state of ``service`` at time ``now`` without recording."""
        state = self._get(service)
        ts = _check_real("now", now)
        if ts < 0.0:
            raise ValueError(f"now must be >= 0, got {ts}")
        self._check_time(state, ts, "now")
        state.advance(ts)
        return state.snapshot(ts)

    def snapshots(self, now: float) -> tuple[Snapshot, ...]:
        """Return snapshots of every service at ``now``, sorted by service name."""
        return tuple(self.snapshot(name, now) for name in sorted(self._services))
