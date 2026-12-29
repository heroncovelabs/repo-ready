"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant d29a-217.  Every service has a sliding window of attempts.  An attempt
is either a first try or a retry.  When the share of retries inside the window
(``retries / attempts``) exceeds the service's retry budget, the service's
circuit opens.  Transitions are driven only by the explicit timestamps given
by the caller, never by the wall clock, so identical input always produces
identical output:

* ``closed``: retries flow normally until the window exceeds the budget with
  at least ``min_attempts`` attempts in it.  Then the circuit opens.
* ``open``: retries are refused until ``cooldown_s`` seconds have passed since
  the circuit opened.  Attempts are still recorded in the window.
* ``half_open``: the first attempt recorded after the cooldown is a probe.  A
  successful probe closes the circuit and clears the window; a failed probe
  opens it again.

Public API: :class:`BudgetPolicy`, :class:`AttemptRecord`,
:class:`CircuitSnapshot`, :class:`RetryBudgetTracker` and
:func:`evaluate_retry_budgets`.  Invalid arguments raise ``TypeError`` when the
type is wrong and ``ValueError`` when the value is out of range; messages never
echo the offending value.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "CLOSED",
    "HALF_OPEN",
    "MAX_MIN_ATTEMPTS",
    "MAX_SECONDS",
    "OPEN",
    "STATES",
    "AttemptRecord",
    "BudgetPolicy",
    "CircuitSnapshot",
    "RetryBudgetTracker",
    "evaluate_retry_budgets",
]

CLOSED: Final = "closed"
OPEN: Final = "open"
HALF_OPEN: Final = "half_open"
STATES: Final = frozenset({CLOSED, OPEN, HALF_OPEN})

# Upper bound for every duration and timestamp in seconds.  Keeping values
# below this bound means no conversion to float can overflow.
MAX_SECONDS: Final = 1e12
MAX_MIN_ATTEMPTS: Final = 1_000_000

_DEFAULT_RETRY_BUDGET: Final = 0.2
_DEFAULT_WINDOW_S: Final = 60.0
_DEFAULT_MIN_ATTEMPTS: Final = 10
_DEFAULT_COOLDOWN_S: Final = 30.0


def _require_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool")
    return value


def _require_seconds(value: object, name: str, *, allow_zero: bool) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be an int or float")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} is out of range")
    if value > MAX_SECONDS:
        raise ValueError(f"{name} is out of range")
    return float(value)


def _require_ratio(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be an int or float")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not 0 < value <= 1:
        raise ValueError(f"{name} must be in (0, 1]")
    return float(value)


def _require_count(value: object, name: str, maximum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} is out of range")
    return value


@dataclass(frozen=True)
class BudgetPolicy:
    """Retry budget and circuit timing shared by every service.

    ``retry_budget_ratio`` is the largest allowed ``retries / attempts`` share
    in the window, in (0, 1].  ``window_s`` is the sliding window length,
    ``min_attempts`` is how many attempts the window needs before the budget
    is enforced, and ``cooldown_s`` is how long an open circuit refuses
    retries.
    """

    retry_budget_ratio: float = _DEFAULT_RETRY_BUDGET
    window_s: float = _DEFAULT_WINDOW_S
    min_attempts: int = _DEFAULT_MIN_ATTEMPTS
    cooldown_s: float = _DEFAULT_COOLDOWN_S

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "retry_budget_ratio", _require_ratio(self.retry_budget_ratio, "retry_budget_ratio")
        )
        object.__setattr__(self, "window_s", _require_seconds(self.window_s, "window_s", allow_zero=False))
        object.__setattr__(self, "min_attempts", _require_count(self.min_attempts, "min_attempts", MAX_MIN_ATTEMPTS))
        object.__setattr__(self, "cooldown_s", _require_seconds(self.cooldown_s, "cooldown_s", allow_zero=False))


@dataclass(frozen=True)
class AttemptRecord:
    """One attempt against a service.

    ``timestamp_s`` is the attempt time in seconds (finite, non-negative).
    ``is_retry`` marks a retry rather than a first try.  ``failed`` marks an
    attempt that failed; it decides the outcome of a half-open probe.
    """

    service: str
    timestamp_s: float
    is_retry: bool = False
    failed: bool = False

    def __post_init__(self) -> None:
        _require_str(self.service, "service")
        object.__setattr__(self, "timestamp_s", _require_seconds(self.timestamp_s, "timestamp_s", allow_zero=True))
        _require_bool(self.is_retry, "is_retry")
        _require_bool(self.failed, "failed")


@dataclass(frozen=True)
class CircuitSnapshot:
    """State of one service's circuit at a given time."""

    service: str
    state: str
    attempts: int
    retries: int
    retry_ratio: float
    opened_at_s: float | None


@dataclass
class _ServiceWindow:
    state: str = CLOSED
    window: deque[tuple[float, bool, bool]] = field(default_factory=deque)
    opened_at: float | None = None
    clock: float | None = None


class RetryBudgetTracker:
    """Track retry ratios and circuit state for many services.

    For one service, records and queries must be given in non-decreasing time
    order: a record's timestamp and a query's ``now`` must not precede the
    latest record or query for that service.  Violations raise ``ValueError``.
    """

    def __init__(self, policy: BudgetPolicy) -> None:
        if type(policy) is not BudgetPolicy:
            raise TypeError("policy must be a BudgetPolicy")
        self._policy = policy
        self._services: dict[str, _ServiceWindow] = {}

    @property
    def policy(self) -> BudgetPolicy:
        return self._policy

    def _get(self, service: str) -> _ServiceWindow:
        entry = self._services.get(service)
        if entry is None:
            entry = _ServiceWindow()
            self._services[service] = entry
        return entry

    def _advance(self, service: str, entry: _ServiceWindow, now: float) -> None:
        if entry.clock is not None and now < entry.clock:
            raise ValueError("now must not precede the latest record or query for the service")
        entry.clock = now
        cutoff = now - self._policy.window_s
        while entry.window and entry.window[0][0] <= cutoff:
            entry.window.popleft()
        if entry.state == CLOSED and self._tripped(entry):
            entry.state = OPEN
            entry.opened_at = now
        elif entry.state == OPEN and entry.opened_at is not None and now - entry.opened_at >= self._policy.cooldown_s:
            entry.state = HALF_OPEN

    def _tripped(self, entry: _ServiceWindow) -> bool:
        attempts = len(entry.window)
        if attempts < self._policy.min_attempts:
            return False
        retries = sum(1 for _, is_retry, _ in entry.window if is_retry)
        return retries / attempts > self._policy.retry_budget_ratio

    def record(self, attempt: AttemptRecord) -> str:
        """Record ``attempt`` and return the service's resulting state."""
        if type(attempt) is not AttemptRecord:
            raise TypeError("attempt must be an AttemptRecord")
        entry = self._get(attempt.service)
        now = attempt.timestamp_s
        self._advance(attempt.service, entry, now)
        if entry.state == HALF_OPEN:
            if attempt.failed:
                entry.state = OPEN
                entry.opened_at = now
            else:
                entry.state = CLOSED
                entry.opened_at = None
                entry.window.clear()
        entry.window.append((now, attempt.is_retry, attempt.failed))
        if entry.state == CLOSED and self._tripped(entry):
            entry.state = OPEN
            entry.opened_at = now
        return entry.state

    def state(self, service: str, now: float) -> str:
        """Return the circuit state of ``service`` at time ``now``."""
        _require_str(service, "service")
        now = _require_seconds(now, "now", allow_zero=True)
        entry = self._get(service)
        self._advance(service, entry, now)
        return entry.state

    def allow_retry(self, service: str, now: float) -> bool:
        """Return whether a retry may be sent at ``now``.

        Retries are allowed while the circuit is closed, and while it is
        half-open so that a probe can be sent.  They are refused while open.
        """
        return self.state(service, now) != OPEN

    def snapshot(self, service: str, now: float) -> CircuitSnapshot:
        """Return the circuit state and window counts for ``service`` at ``now``."""
        state = self.state(service, now)
        entry = self._services[service]
        attempts = len(entry.window)
        retries = sum(1 for _, is_retry, _ in entry.window if is_retry)
        ratio = retries / attempts if attempts else 0.0
        return CircuitSnapshot(
            service=service,
            state=state,
            attempts=attempts,
            retries=retries,
            retry_ratio=ratio,
            opened_at_s=entry.opened_at if state == OPEN else None,
        )

    def snapshots(self, now: float) -> tuple[CircuitSnapshot, ...]:
        """Return snapshots for every tracked service, sorted by service name."""
        now = _require_seconds(now, "now", allow_zero=True)
        return tuple(self.snapshot(service, now) for service in sorted(self._services))


def evaluate_retry_budgets(
    records: Iterable[AttemptRecord],
    policy: BudgetPolicy,
    now: float,
) -> tuple[CircuitSnapshot, ...]:
    """Replay ``records`` under ``policy`` and snapshot every service at ``now``.

    The input order does not matter: records are replayed sorted by
    ``(service, timestamp_s, is_retry, failed)``.  ``now`` must not precede any
    record.
    """
    if isinstance(records, (str, bytes, bytearray)):
        raise TypeError("records must be an iterable of AttemptRecord")
    items = list(records)
    for item in items:
        if type(item) is not AttemptRecord:
            raise TypeError("records must contain only AttemptRecord values")
    now = _require_seconds(now, "now", allow_zero=True)
    if any(item.timestamp_s > now for item in items):
        raise ValueError("now must not precede any record")
    tracker = RetryBudgetTracker(policy)
    for item in sorted(items, key=lambda r: (r.service, r.timestamp_s, r.is_retry, r.failed)):
        tracker.record(item)
    return tracker.snapshots(now)
