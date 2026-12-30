"""Retry budget (variant d30a-197): sliding-window retry ratios per service.

Each request record names a service, an integer timestamp in seconds and
whether the request was a retry.  For every service a sliding window covering
``(t - window_s, t]`` tracks how many requests and retries were seen.  When the
window holds at least ``min_requests`` requests and the retry ratio exceeds
``max_retry_ratio`` the service's circuit opens.  It closes again exactly
``open_duration_s`` seconds later, at which point the window is cleared so the
service starts over with a fresh budget.  Requests arriving while the circuit
is open are counted as rejected and do not enter the window.

Evaluation is deterministic and independent of input order: records are
processed sorted by timestamp, then service, then non-retries before retries.
Ratios are compared with exact fractions so boundary values behave
predictably; a ratio exactly equal to the budget does not open the circuit.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RECORD_KEYS = frozenset({"service", "timestamp", "retried"})


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Error budget for one service."""

    window_s: int
    max_retry_ratio: float
    min_requests: int = 1
    open_duration_s: int = 30

    def __post_init__(self) -> None:
        _require_int("window_s", self.window_s, minimum=1)
        _require_int("min_requests", self.min_requests, minimum=1)
        _require_int("open_duration_s", self.open_duration_s, minimum=1)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("max_retry_ratio must be a number")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be between 0 and 1")


@dataclass(frozen=True)
class RequestRecord:
    """One observed request."""

    service: str
    timestamp: int
    retried: bool

    def __post_init__(self) -> None:
        _require_service(self.service)
        _require_int("timestamp", self.timestamp, minimum=0)
        if not isinstance(self.retried, bool):
            raise TypeError("retried must be a bool")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change for one service."""

    service: str
    timestamp: int
    state: CircuitState
    requests: int
    retries: int


@dataclass(frozen=True)
class ServiceStatus:
    """Final window and circuit state for one service."""

    service: str
    state: CircuitState
    requests: int
    retries: int
    retry_ratio: float
    rejected: int
    opened_at: int | None


@dataclass(frozen=True)
class RetryBudgetReport:
    """Statuses sorted by service and transitions in chronological order."""

    statuses: tuple[ServiceStatus, ...]
    transitions: tuple[CircuitTransition, ...]


def parse_record(raw: RequestRecord | Mapping[str, object]) -> RequestRecord:
    """Return ``raw`` as a validated :class:`RequestRecord`.

    Mappings must have exactly the keys ``service``, ``timestamp`` and
    ``retried``.  Raises ``TypeError`` for unsupported types and ``ValueError``
    for missing or unexpected keys and out-of-range values.
    """
    if isinstance(raw, RequestRecord):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError("record must be a RequestRecord or a mapping")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise ValueError(f"record keys invalid: missing={missing} unexpected={extra}")
    return RequestRecord(
        service=raw["service"],  # type: ignore[arg-type]
        timestamp=raw["timestamp"],  # type: ignore[arg-type]
        retried=raw["retried"],  # type: ignore[arg-type]
    )


def evaluate_retry_budget(
    records: Iterable[RequestRecord | Mapping[str, object]],
    policies: Mapping[str, RetryBudgetPolicy],
    *,
    default_policy: RetryBudgetPolicy | None = None,
    now: int | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` against per-service ``policies``.

    Services without an entry in ``policies`` use ``default_policy``; if that
    is ``None`` such records raise ``ValueError``.  ``now`` is the time at
    which final statuses are reported and defaults to the latest record
    timestamp (or 0 without records); it must not precede any record.
    """
    if not isinstance(policies, Mapping):
        raise TypeError("policies must be a mapping")
    for service, policy in policies.items():
        _require_service(service)
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError("policies values must be RetryBudgetPolicy")
    if default_policy is not None and not isinstance(default_policy, RetryBudgetPolicy):
        raise TypeError("default_policy must be a RetryBudgetPolicy")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of records")

    parsed = sorted(
        (parse_record(raw) for raw in records),
        key=lambda record: (record.timestamp, record.service, record.retried),
    )
    latest = parsed[-1].timestamp if parsed else 0
    if now is None:
        now = latest
    else:
        _require_int("now", now, minimum=0)
        if now < latest:
            raise ValueError("now must not precede the latest record")

    trackers: dict[str, _ServiceTracker] = {}
    for service, policy in policies.items():
        trackers[service] = _ServiceTracker(service, policy)
    for record in parsed:
        tracker = trackers.get(record.service)
        if tracker is None:
            if default_policy is None:
                raise ValueError(f"no policy for service {record.service!r}")
            tracker = trackers[record.service] = _ServiceTracker(record.service, default_policy)
        tracker.observe(record)

    transitions: list[CircuitTransition] = []
    statuses: list[ServiceStatus] = []
    for service in sorted(trackers):
        tracker = trackers[service]
        tracker.advance(now)
        transitions.extend(tracker.transitions)
        statuses.append(tracker.status())
    transitions.sort(key=lambda item: item.timestamp)
    return RetryBudgetReport(statuses=tuple(statuses), transitions=tuple(transitions))


class _ServiceTracker:
    def __init__(self, service: str, policy: RetryBudgetPolicy) -> None:
        self.service = service
        self.policy = policy
        self.budget = Fraction(repr(float(policy.max_retry_ratio)))
        self.window: deque[RequestRecord] = deque()
        self.retries = 0
        self.rejected = 0
        self.opened_at: int | None = None
        self.transitions: list[CircuitTransition] = []

    def observe(self, record: RequestRecord) -> None:
        self.advance(record.timestamp)
        if self.opened_at is not None:
            self.rejected += 1
            return
        self.window.append(record)
        self.retries += record.retried
        requests = len(self.window)
        if requests >= self.policy.min_requests and Fraction(self.retries, requests) > self.budget:
            self.opened_at = record.timestamp
            self._transition(record.timestamp, CircuitState.OPEN)

    def advance(self, timestamp: int) -> None:
        if self.opened_at is not None:
            closes_at = self.opened_at + self.policy.open_duration_s
            if timestamp < closes_at:
                return
            self.window.clear()
            self.retries = 0
            self.opened_at = None
            self._transition(closes_at, CircuitState.CLOSED)
        cutoff = timestamp - self.policy.window_s
        while self.window and self.window[0].timestamp <= cutoff:
            self.retries -= self.window.popleft().retried

    def status(self) -> ServiceStatus:
        requests = len(self.window)
        return ServiceStatus(
            service=self.service,
            state=CircuitState.CLOSED if self.opened_at is None else CircuitState.OPEN,
            requests=requests,
            retries=self.retries,
            retry_ratio=self.retries / requests if requests else 0.0,
            rejected=self.rejected,
            opened_at=self.opened_at,
        )

    def _transition(self, timestamp: int, state: CircuitState) -> None:
        self.transitions.append(
            CircuitTransition(
                service=self.service,
                timestamp=timestamp,
                state=state,
                requests=len(self.window),
                retries=self.retries,
            )
        )


def _require_int(name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _require_service(service: object) -> None:
    if not isinstance(service, str):
        raise TypeError("service must be a str")
    if not _SERVICE_RE.fullmatch(service):
        raise ValueError("service name is malformed")
