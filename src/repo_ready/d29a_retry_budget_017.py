"""Sliding-window retry budgets with deterministic circuit transitions.

A :class:`RetryBudgetTracker` follows one service. Each attempt is recorded as a
:class:`RequestOutcome` (timestamp, whether it was a retry, whether it failed).
Within a sliding window the tracker compares the retry ratio and the error
ratio against the limits of a :class:`RetryBudgetConfig`:

- ``CLOSED``: requests flow. When the window holds at least ``min_requests``
  attempts and either ratio exceeds its limit, the circuit opens.
- ``OPEN``: requests are refused until ``open_seconds`` have passed.
- ``HALF_OPEN``: after the open period only outcomes recorded from that moment
  on are judged. Once ``min_requests`` probes have been seen, the circuit closes
  when they are within budget and re-opens otherwise.

Transitions depend only on the timestamps supplied by the caller, never on the
wall clock, so the same input always produces the same states. Timestamps must
be non-decreasing per tracker.

Standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CLOSED",
    "OPEN",
    "HALF_OPEN",
    "CIRCUIT_STATES",
    "RequestOutcome",
    "RetryBudgetConfig",
    "BudgetSnapshot",
    "RetryBudgetTracker",
    "summarize",
]

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"
CIRCUIT_STATES = (CLOSED, OPEN, HALF_OPEN)


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be represented") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _check_ratio(name: str, value: object) -> float:
    number = _check_real(name, value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {number}")
    return number


@dataclass(frozen=True)
class RequestOutcome:
    """One attempt against a service."""

    timestamp: float
    is_retry: bool
    failed: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _check_real("timestamp", self.timestamp))
        _check_bool("is_retry", self.is_retry)
        _check_bool("failed", self.failed)


@dataclass(frozen=True)
class RetryBudgetConfig:
    """Limits for one service.

    ``window_seconds`` is the sliding window length, ``max_retry_ratio`` and
    ``error_budget`` are fractions in ``[0, 1]``, ``min_requests`` is the number
    of attempts needed before a ratio is judged, and ``open_seconds`` is how long
    the circuit stays open before probing.
    """

    window_seconds: float
    max_retry_ratio: float
    error_budget: float
    min_requests: int = 1
    open_seconds: float = 30.0

    def __post_init__(self) -> None:
        window = _check_real("window_seconds", self.window_seconds)
        if window <= 0:
            raise ValueError("window_seconds must be > 0")
        open_for = _check_real("open_seconds", self.open_seconds)
        if open_for <= 0:
            raise ValueError("open_seconds must be > 0")
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "open_seconds", open_for)
        object.__setattr__(self, "max_retry_ratio", _check_ratio("max_retry_ratio", self.max_retry_ratio))
        object.__setattr__(self, "error_budget", _check_ratio("error_budget", self.error_budget))
        object.__setattr__(self, "min_requests", _check_int("min_requests", self.min_requests, 1))


@dataclass(frozen=True)
class BudgetSnapshot:
    """Window statistics and circuit state for one service at one instant."""

    service: str
    state: str
    now: float
    requests: int
    retries: int
    failures: int
    retry_ratio: float
    error_ratio: float


def _ratio(part: int, total: int) -> float:
    return part / total if total else 0.0


def _over_budget(config: RetryBudgetConfig, requests: int, retries: int, failures: int) -> bool:
    if requests < config.min_requests:
        return False
    return (
        _ratio(retries, requests) > config.max_retry_ratio
        or _ratio(failures, requests) > config.error_budget
    )


@dataclass
class RetryBudgetTracker:
    """Tracks retry and error ratios for one service and drives its circuit."""

    service: str
    config: RetryBudgetConfig
    _outcomes: list[RequestOutcome] = field(default_factory=list, init=False, repr=False)
    _state: str = field(default=CLOSED, init=False, repr=False)
    _opened_at: float | None = field(default=None, init=False, repr=False)
    _probe_start: float | None = field(default=None, init=False, repr=False)
    _clock: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.service, str):
            raise TypeError(f"service must be a str, got {type(self.service).__name__}")
        if not self.service.strip():
            raise ValueError("service must be a non-empty string")
        if not isinstance(self.config, RetryBudgetConfig):
            raise TypeError("config must be a RetryBudgetConfig")

    @property
    def state(self) -> str:
        """Current circuit state, without advancing the clock."""
        return self._state

    def record(self, outcome: RequestOutcome) -> str:
        """Record an attempt, advance the circuit to its timestamp and return the state."""
        if not isinstance(outcome, RequestOutcome):
            raise TypeError(f"outcome must be a RequestOutcome, got {type(outcome).__name__}")
        self._check_clock(outcome.timestamp)
        self._outcomes.append(outcome)
        self._evaluate(outcome.timestamp)
        return self._state

    def allow_request(self, now: float) -> bool:
        """Return True when an attempt at ``now`` may be sent (not while OPEN)."""
        self._advance(_check_real("now", now))
        return self._state != OPEN

    def snapshot(self, now: float) -> BudgetSnapshot:
        """Advance the circuit to ``now`` and report window statistics."""
        stamp = _check_real("now", now)
        self._advance(stamp)
        outcomes = self._window(stamp)
        requests, retries, failures = _counts(outcomes)
        return BudgetSnapshot(
            service=self.service,
            state=self._state,
            now=stamp,
            requests=requests,
            retries=retries,
            failures=failures,
            retry_ratio=_ratio(retries, requests),
            error_ratio=_ratio(failures, requests),
        )

    def _window(self, now: float) -> list[RequestOutcome]:
        if self._state == HALF_OPEN:
            start = self._probe_start
            return [o for o in self._outcomes if start is not None and o.timestamp >= start]
        cutoff = now - self.config.window_seconds
        return [o for o in self._outcomes if o.timestamp >= cutoff]

    def _check_clock(self, now: float) -> None:
        if self._clock is not None and now < self._clock:
            raise ValueError(f"timestamps must be non-decreasing: {now} < {self._clock}")
        self._clock = now

    def _advance(self, now: float) -> None:
        self._check_clock(now)
        self._evaluate(now)

    def _evaluate(self, now: float) -> None:
        if self._state == OPEN and self._opened_at is not None:
            if now - self._opened_at >= self.config.open_seconds:
                self._state = HALF_OPEN
                self._probe_start = now
        if self._state == CLOSED:
            requests, retries, failures = _counts(self._window(now))
            if _over_budget(self.config, requests, retries, failures):
                self._open(now)
        elif self._state == HALF_OPEN:
            probes = self._window(now)
            requests, retries, failures = _counts(probes)
            if requests >= self.config.min_requests:
                if _over_budget(self.config, requests, retries, failures):
                    self._open(now)
                else:
                    self._state = CLOSED
                    self._opened_at = None
                    self._probe_start = None
                    self._outcomes = []

    def _open(self, now: float) -> None:
        self._state = OPEN
        self._opened_at = now
        self._probe_start = None


def _counts(outcomes: Iterable[RequestOutcome]) -> tuple[int, int, int]:
    requests = retries = failures = 0
    for outcome in outcomes:
        requests += 1
        if outcome.is_retry:
            retries += 1
        if outcome.failed:
            failures += 1
    return requests, retries, failures


def summarize(trackers: Iterable[RetryBudgetTracker], now: float) -> tuple[BudgetSnapshot, ...]:
    """Snapshot several trackers at ``now``, ordered by service name.

    Raises ``TypeError`` for non-tracker items and ``ValueError`` when two
    trackers share a service name.
    """
    stamp = _check_real("now", now)
    items = list(trackers)
    for item in items:
        if not isinstance(item, RetryBudgetTracker):
            raise TypeError(f"trackers must contain RetryBudgetTracker, got {type(item).__name__}")
    names = [t.service for t in items]
    if len(set(names)) != len(names):
        raise ValueError("duplicate service names in trackers")
    return tuple(t.snapshot(stamp) for t in sorted(items, key=lambda t: t.service))
