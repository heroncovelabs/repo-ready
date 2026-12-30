"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  A :class:`RetryBudget` declares, for one service, the
largest share of requests that may be retries (``max_retry_ratio``) measured
over a sliding window of ``window_seconds``.  :class:`RetryBudgetTracker`
receives :class:`RetryObservation` records (or mappings with the same keys)
and reports, for any ``now``:

- ``requests`` and ``retries`` inside the window ``(now - window, now]``;
- ``retry_ratio``: ``retries / requests`` (``0.0`` when there are none);
- ``state``: ``"open"`` when at least ``min_requests`` requests were seen and
  the ratio is strictly greater than the budget, otherwise ``"closed"``.

Every state change is appended to the tracker's transition log as a
:class:`CircuitTransition`, so the circuit history is deterministic.
Observations must arrive in non-decreasing timestamp order per service.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

__all__ = [
    "CLOSED",
    "OPEN",
    "STATES",
    "CircuitTransition",
    "RetryBudget",
    "RetryBudgetStatus",
    "RetryBudgetTracker",
    "RetryObservation",
    "parse_observation",
]

CLOSED = "closed"
OPEN = "open"

#: Circuit states, closed (traffic flows) and open (retry budget exhausted).
STATES = (CLOSED, OPEN)


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


def _check_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


@dataclass(frozen=True)
class RetryObservation:
    """One request seen by a service; ``is_retry`` marks a retried attempt."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        timestamp = _check_number(self.timestamp, "timestamp")
        if timestamp < 0:
            raise ValueError("timestamp must be >= 0")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class RetryBudget:
    """Retry allowance for one service.

    ``max_retry_ratio`` must lie in ``(0, 1]``; ``window_seconds`` must be
    positive; ``min_requests`` (at least 1) is the sample size needed before
    the circuit may open.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 < ratio <= 1:
            raise ValueError("max_retry_ratio must be in (0, 1]")
        window = _check_number(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be > 0")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be >= 1")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)


@dataclass(frozen=True)
class RetryBudgetStatus:
    """Window statistics and circuit state for one service at time ``now``."""

    service: str
    now: float
    requests: int
    retries: int
    retry_ratio: float
    state: str


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for one service at ``timestamp``."""

    service: str
    timestamp: float
    from_state: str
    to_state: str


def parse_observation(record: Mapping[str, object]) -> RetryObservation:
    """Build a :class:`RetryObservation` from a mapping with ``service``,
    ``timestamp`` and ``is_retry`` keys.  Malformed records raise
    ``ValueError`` (missing keys) or ``TypeError``/``ValueError`` (bad values).
    """
    if not isinstance(record, Mapping):
        raise TypeError("observation record must be a mapping")
    missing = [key for key in ("service", "timestamp", "is_retry") if key not in record]
    if missing:
        raise ValueError(f"observation record missing keys: {', '.join(missing)}")
    return RetryObservation(
        service=record["service"],  # type: ignore[arg-type]
        timestamp=record["timestamp"],  # type: ignore[arg-type]
        is_retry=record["is_retry"],  # type: ignore[arg-type]
    )


class RetryBudgetTracker:
    """Sliding-window retry tracker over a fixed set of service budgets."""

    def __init__(self, budgets: Iterable[RetryBudget]) -> None:
        self._budgets: dict[str, RetryBudget] = {}
        for budget in budgets:
            if not isinstance(budget, RetryBudget):
                raise TypeError("budgets must contain RetryBudget instances")
            if budget.service in self._budgets:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._budgets[budget.service] = budget
        self._events: dict[str, deque[tuple[float, bool]]] = {
            service: deque() for service in self._budgets
        }
        self._last_seen: dict[str, float] = {}
        self._states: dict[str, str] = {service: CLOSED for service in self._budgets}
        self._transitions: list[CircuitTransition] = []

    def _budget(self, service: str) -> RetryBudget:
        if service not in self._budgets:
            raise KeyError(f"no retry budget configured for service {service!r}")
        return self._budgets[service]

    def record(self, observation: RetryObservation | Mapping[str, object]) -> None:
        """Add one observation; mappings are parsed with :func:`parse_observation`."""
        if not isinstance(observation, RetryObservation):
            observation = parse_observation(observation)
        budget = self._budget(observation.service)
        service = observation.service
        last = self._last_seen.get(service)
        if last is not None and observation.timestamp < last:
            raise ValueError(
                f"observations for {service!r} must be in non-decreasing timestamp order"
            )
        self._last_seen[service] = observation.timestamp
        events = self._events[service]
        events.append((observation.timestamp, observation.is_retry))
        # Drop events that can never fall inside a future window.
        cutoff = observation.timestamp - budget.window_seconds
        while events and events[0][0] <= cutoff:
            events.popleft()

    def status(self, service: str, now: float) -> RetryBudgetStatus:
        """Evaluate ``service`` at ``now`` and log any circuit transition."""
        budget = self._budget(service)
        now_value = _check_number(now, "now")
        if now_value < 0:
            raise ValueError("now must be >= 0")
        last = self._last_seen.get(service)
        if last is not None and now_value < last:
            raise ValueError(f"now must not precede the last observation for {service!r}")
        cutoff = now_value - budget.window_seconds
        requests = 0
        retries = 0
        for timestamp, is_retry in self._events[service]:
            if cutoff < timestamp <= now_value:
                requests += 1
                if is_retry:
                    retries += 1
        ratio = retries / requests if requests else 0.0
        state = (
            OPEN
            if requests >= budget.min_requests and ratio > budget.max_retry_ratio
            else CLOSED
        )
        previous = self._states[service]
        if state != previous:
            self._transitions.append(CircuitTransition(service, now_value, previous, state))
            self._states[service] = state
        return RetryBudgetStatus(
            service=service,
            now=now_value,
            requests=requests,
            retries=retries,
            retry_ratio=ratio,
            state=state,
        )

    def statuses(self, now: float) -> list[RetryBudgetStatus]:
        """Evaluate every configured service at ``now``, sorted by service name."""
        return [self.status(service, now) for service in sorted(self._budgets)]

    def transitions(self, service: str | None = None) -> tuple[CircuitTransition, ...]:
        """Return the transition log in order, optionally for one service."""
        if service is None:
            return tuple(self._transitions)
        self._budget(service)
        return tuple(t for t in self._transitions if t.service == service)
