"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service has a :class:`BudgetPolicy` describing how large a share of its
recent requests may be retries.  :func:`evaluate_retry_budgets` replays
:class:`RequestRecord` observations through a sliding window of
``window_s`` seconds per service and reports every circuit transition:

* A ``closed`` circuit opens when the window holds at least ``min_requests``
  requests and the retry ratio strictly exceeds ``max_retry_ratio``.
* An ``open`` circuit closes once ``cooldown_s`` seconds have passed since it
  opened and the retry ratio is back within budget.

The window for a record at time ``t`` covers ``(t - window_s, t]``.  Records
are replayed in ``(timestamp, service, is_retry)`` order, so the result does
not depend on input order.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

_RECORD_FIELDS = frozenset({"service", "timestamp", "is_retry"})


class RetryBudgetError(ValueError):
    """Raised for malformed policies or request records."""


class CircuitState(str, Enum):
    """State of a per-service circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"


def _require_service(value: object, owner: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RetryBudgetError(f"{owner}.service must be a non-empty string")
    return value


def _require_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryBudgetError(f"{name} must be a number")
    if not math.isfinite(value):
        raise RetryBudgetError(f"{name} must be finite")
    return value


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryBudgetError(f"{name} must be an integer")
    if value < minimum:
        raise RetryBudgetError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class BudgetPolicy:
    """Retry budget for one service."""

    service: str
    window_s: float
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: float = 0

    def __post_init__(self) -> None:
        _require_service(self.service, "BudgetPolicy")
        if _require_number(self.window_s, "window_s") <= 0:
            raise RetryBudgetError("window_s must be > 0")
        ratio = _require_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 <= ratio <= 1:
            raise RetryBudgetError("max_retry_ratio must be between 0 and 1")
        _require_int(self.min_requests, "min_requests", 1)
        if _require_number(self.cooldown_s, "cooldown_s") < 0:
            raise RetryBudgetError("cooldown_s must be >= 0")


@dataclass(frozen=True)
class RequestRecord:
    """One observed request; ``is_retry`` marks a retried attempt."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _require_service(self.service, "RequestRecord")
        if _require_number(self.timestamp, "timestamp") < 0:
            raise RetryBudgetError("timestamp must be >= 0")
        if not isinstance(self.is_retry, bool):
            raise RetryBudgetError("is_retry must be a bool")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> RequestRecord:
        """Build a record from a mapping with exactly the record fields."""
        if not isinstance(raw, Mapping):
            raise RetryBudgetError("record must be a mapping")
        missing = sorted(_RECORD_FIELDS - raw.keys())
        if missing:
            raise RetryBudgetError(f"record is missing fields: {', '.join(missing)}")
        extra = sorted(str(key) for key in raw.keys() - _RECORD_FIELDS)
        if extra:
            raise RetryBudgetError(f"record has unknown fields: {', '.join(extra)}")
        return cls(
            service=raw["service"],  # type: ignore[arg-type]
            timestamp=raw["timestamp"],  # type: ignore[arg-type]
            is_retry=raw["is_retry"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class Transition:
    """A circuit state change caused by the record at ``timestamp``."""

    service: str
    timestamp: float
    from_state: CircuitState
    to_state: CircuitState
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Final window counts and circuit state for one service."""

    service: str
    state: CircuitState
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Result of :func:`evaluate_retry_budgets`, ordered by service name."""

    statuses: tuple[ServiceStatus, ...]
    transitions: tuple[Transition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        return tuple(s.service for s in self.statuses if s.state is CircuitState.OPEN)


class _ServiceTracker:
    def __init__(self, policy: BudgetPolicy) -> None:
        self.policy = policy
        self.window: deque[RequestRecord] = deque()
        self.retries = 0
        self.state = CircuitState.CLOSED
        self.opened_at = 0.0

    def ratio(self) -> float:
        return self.retries / len(self.window) if self.window else 0.0

    def observe(self, record: RequestRecord) -> Transition | None:
        self.window.append(record)
        self.retries += record.is_retry
        cutoff = record.timestamp - self.policy.window_s
        while self.window[0].timestamp <= cutoff:
            self.retries -= self.window.popleft().is_retry

        ratio = self.ratio()
        over_budget = ratio > self.policy.max_retry_ratio
        previous = self.state
        if previous is CircuitState.CLOSED:
            if over_budget and len(self.window) >= self.policy.min_requests:
                self.state = CircuitState.OPEN
                self.opened_at = record.timestamp
        elif not over_budget and record.timestamp - self.opened_at >= self.policy.cooldown_s:
            self.state = CircuitState.CLOSED

        if self.state is previous:
            return None
        return Transition(
            service=record.service,
            timestamp=record.timestamp,
            from_state=previous,
            to_state=self.state,
            requests=len(self.window),
            retries=self.retries,
            retry_ratio=ratio,
        )

    def status(self) -> ServiceStatus:
        return ServiceStatus(
            service=self.policy.service,
            state=self.state,
            requests=len(self.window),
            retries=self.retries,
            retry_ratio=self.ratio(),
        )


def _coerce_record(raw: RequestRecord | Mapping[str, object]) -> RequestRecord:
    if isinstance(raw, RequestRecord):
        return raw
    return RequestRecord.from_mapping(raw)


def evaluate_retry_budgets(
    policies: Iterable[BudgetPolicy],
    records: Iterable[RequestRecord | Mapping[str, object]],
) -> RetryBudgetReport:
    """Replay ``records`` against per-service ``policies``.

    Records may be :class:`RequestRecord` instances or mappings with exactly
    ``service``, ``timestamp`` and ``is_retry``.  Raises
    :class:`RetryBudgetError` for duplicate policies, malformed records or
    records for a service without a policy.
    """
    trackers: dict[str, _ServiceTracker] = {}
    for policy in policies:
        if not isinstance(policy, BudgetPolicy):
            raise RetryBudgetError("policies must be BudgetPolicy instances")
        if policy.service in trackers:
            raise RetryBudgetError(f"duplicate policy for service {policy.service!r}")
        trackers[policy.service] = _ServiceTracker(policy)

    parsed = [_coerce_record(raw) for raw in records]
    for record in parsed:
        if record.service not in trackers:
            raise RetryBudgetError(f"no policy for service {record.service!r}")
    parsed.sort(key=lambda r: (r.timestamp, r.service, r.is_retry))

    transitions = []
    for record in parsed:
        transition = trackers[record.service].observe(record)
        if transition is not None:
            transitions.append(transition)

    statuses = tuple(trackers[name].status() for name in sorted(trackers))
    return RetryBudgetReport(statuses=statuses, transitions=tuple(transitions))
