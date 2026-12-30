"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request records,
given as mappings with exactly these keys:

- ``service``: service name, letters, digits, ``.``, ``_`` or ``-``, starting
  with a letter or digit;
- ``timestamp``: non-negative integer seconds;
- ``retry``: ``True`` when the request is a retry, ``False`` for a first try.

Each service has a :class:`RetryBudgetPolicy`.  Its sliding window holds the
requests of the last ``window_s`` seconds, ``(now - window_s, now]``.  The
circuit breaker of a service moves deterministically between two states:

- ``closed`` -> ``open``: after a request is accepted, the window holds at
  least ``min_requests`` requests and its retry ratio is strictly greater than
  ``max_retry_ratio``.  The circuit stays open until
  ``timestamp + open_duration_s``.
- ``open`` -> ``closed``: at the first request at or after the open deadline.
  The transition is stamped with the deadline, the window is cleared and the
  request is then evaluated as usual.

Requests arriving while the circuit is open are rejected and do not enter the
window.  Records are replayed in ``(timestamp, service, retry)`` order, so the
result does not depend on the input order.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CLOSED",
    "OPEN",
    "CircuitTransition",
    "RetryBudgetPolicy",
    "RetryBudgetReport",
    "ServiceBudget",
    "evaluate_retry_budgets",
]

CLOSED = "closed"
OPEN = "open"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return value


def _check_service(value: object, field: str) -> str:
    if not isinstance(value, str) or not _SERVICE_RE.fullmatch(value):
        raise ValueError(f"{field} is not a valid service name: {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Error budget of one service; raises :class:`ValueError` when invalid."""

    window_s: int
    max_retry_ratio: float
    min_requests: int = 1
    open_duration_s: int = 60

    def __post_init__(self) -> None:
        _check_int(self.window_s, "window_s", 1)
        _check_int(self.min_requests, "min_requests", 1)
        _check_int(self.open_duration_s, "open_duration_s", 1)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change and the window that caused it."""

    service: str
    timestamp: int
    state: str
    window_requests: int
    window_retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceBudget:
    """Final state of one service after all records are replayed."""

    service: str
    state: str
    open_until: int | None
    window_requests: int
    window_retries: int
    retry_ratio: float
    accepted: int
    rejected: int


@dataclass(frozen=True)
class RetryBudgetReport:
    """Chronological transitions and per-service budgets sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceBudget, ...]


@dataclass(frozen=True)
class _Record:
    service: str
    timestamp: int
    retry: bool


def _parse_record(index: int, item: object) -> _Record:
    if not isinstance(item, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {item!r}")
    keys = set(item)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"record {index} has missing keys {missing} or unknown keys {unknown}")
    retry = item["retry"]
    if not isinstance(retry, bool):
        raise ValueError(f"record {index} retry must be a bool, got {retry!r}")
    return _Record(
        service=_check_service(item["service"], f"record {index} service"),
        timestamp=_check_int(item["timestamp"], f"record {index} timestamp", 0),
        retry=retry,
    )


class _Circuit:
    def __init__(self, service: str, policy: RetryBudgetPolicy) -> None:
        self.service = service
        self.policy = policy
        self.window: deque[_Record] = deque()
        self.retries = 0
        self.open_until: int | None = None
        self.accepted = 0
        self.rejected = 0

    @property
    def ratio(self) -> float:
        return self.retries / len(self.window) if self.window else 0.0

    def _transition(self, timestamp: int, state: str) -> CircuitTransition:
        return CircuitTransition(
            service=self.service,
            timestamp=timestamp,
            state=state,
            window_requests=len(self.window),
            window_retries=self.retries,
            retry_ratio=self.ratio,
        )

    def observe(self, record: _Record) -> list[CircuitTransition]:
        transitions = []
        if self.open_until is not None:
            if record.timestamp < self.open_until:
                self.rejected += 1
                return transitions
            self.window.clear()
            self.retries = 0
            transitions.append(self._transition(self.open_until, CLOSED))
            self.open_until = None

        horizon = record.timestamp - self.policy.window_s
        while self.window and self.window[0].timestamp <= horizon:
            self.retries -= self.window.popleft().retry
        self.window.append(record)
        self.retries += record.retry
        self.accepted += 1

        if len(self.window) >= self.policy.min_requests and self.ratio > self.policy.max_retry_ratio:
            self.open_until = record.timestamp + self.policy.open_duration_s
            transitions.append(self._transition(record.timestamp, OPEN))
        return transitions

    def summary(self) -> ServiceBudget:
        return ServiceBudget(
            service=self.service,
            state=CLOSED if self.open_until is None else OPEN,
            open_until=self.open_until,
            window_requests=len(self.window),
            window_retries=self.retries,
            retry_ratio=self.ratio,
            accepted=self.accepted,
            rejected=self.rejected,
        )


def evaluate_retry_budgets(
    records: Iterable[Mapping[str, object]],
    policies: Mapping[str, RetryBudgetPolicy],
    *,
    default_policy: RetryBudgetPolicy | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` against per-service ``policies``.

    Services without an entry in ``policies`` use ``default_policy``.  Every
    service in ``policies`` is reported, even without records.

    Raises :class:`ValueError` for a malformed record, policy or service name,
    or for a record whose service has no policy and no default is given.
    """
    if not isinstance(policies, Mapping):
        raise ValueError(f"policies must be a mapping, got {policies!r}")
    if default_policy is not None and not isinstance(default_policy, RetryBudgetPolicy):
        raise ValueError(f"default_policy must be a RetryBudgetPolicy, got {default_policy!r}")
    circuits: dict[str, _Circuit] = {}
    for service, policy in policies.items():
        _check_service(service, "policy service")
        if not isinstance(policy, RetryBudgetPolicy):
            raise ValueError(f"policy for {service!r} must be a RetryBudgetPolicy, got {policy!r}")
        circuits[service] = _Circuit(service, policy)

    parsed = [_parse_record(index, item) for index, item in enumerate(records)]
    for record in parsed:
        if record.service not in circuits:
            if default_policy is None:
                raise ValueError(f"no retry budget policy for service {record.service!r}")
            circuits[record.service] = _Circuit(record.service, default_policy)

    transitions: list[CircuitTransition] = []
    for record in sorted(parsed, key=lambda r: (r.timestamp, r.service, r.retry)):
        transitions.extend(circuits[record.service].observe(record))
    # A close is stamped with its deadline, which may predate transitions of
    # other services; the stable sort keeps each service's own order.
    transitions.sort(key=lambda t: (t.timestamp, t.service))
    return RetryBudgetReport(
        transitions=tuple(transitions),
        services=tuple(circuits[name].summary() for name in sorted(circuits)),
    )
