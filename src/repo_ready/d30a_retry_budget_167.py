"""Sliding-window retry budgets with deterministic circuit transitions (variant d30a-167).

Each service has a :class:`RetryBudgetPolicy`: a window length in seconds, the
maximum tolerated share of retries among all requests in that window, and the
minimum number of requests before the circuit may open.  A circuit opens when
the retry ratio strictly exceeds the budget and closes again once it is back
within budget.  Records are processed in ``(timestamp, service, input index)``
order, so identical input always yields identical output.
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
    "RequestRecord",
    "RetryBudgetPolicy",
    "ServiceBudgetStatus",
    "evaluate_retry_budgets",
    "parse_record",
    "parse_records",
    "simulate_circuit",
]

CLOSED = "closed"
OPEN = "open"

_SERVICE_RE = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?")
_RECORD_KEYS = frozenset({"service", "timestamp", "is_retry"})


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, got {type(value).__name__}")
    if not _SERVICE_RE.fullmatch(value):
        raise ValueError(f"invalid service name: {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Error budget for one service."""

    window_s: int
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _require_int("window_s", self.window_s, 1)
        _require_int("min_requests", self.min_requests, 1)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError(f"max_retry_ratio must be a number, got {type(ratio).__name__}")
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio}")


@dataclass(frozen=True)
class RequestRecord:
    """A single request observed for a service at an integer epoch second."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _require_service(self.service)
        _require_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise TypeError(f"is_retry must be a bool, got {type(self.is_retry).__name__}")


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """Window totals and circuit state for one service at a point in time."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    state: str


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change triggered by the record at ``timestamp``."""

    service: str
    timestamp: int
    from_state: str
    to_state: str
    requests: int
    retries: int
    retry_ratio: float


def parse_record(raw: object) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the expected keys."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    missing = sorted(_RECORD_KEYS - keys)
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(unknown)}")
    return RequestRecord(
        service=raw["service"],
        timestamp=raw["timestamp"],
        is_retry=raw["is_retry"],
    )


def parse_records(raws: Iterable[object]) -> list[RequestRecord]:
    """Parse every raw record, reporting the index of the first malformed one."""
    records = []
    for index, raw in enumerate(raws):
        try:
            records.append(parse_record(raw))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return records


def _validate_policies(policies: object) -> None:
    if not isinstance(policies, Mapping):
        raise TypeError(f"policies must be a mapping, got {type(policies).__name__}")
    for service, policy in policies.items():
        _require_service(service)
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError(f"policy for {service!r} must be a RetryBudgetPolicy")


def _ordered(
    records: Iterable[RequestRecord], policies: Mapping[str, RetryBudgetPolicy]
) -> list[RequestRecord]:
    indexed = []
    for index, record in enumerate(records):
        if not isinstance(record, RequestRecord):
            raise TypeError(f"record {index} must be a RequestRecord")
        if record.service not in policies:
            raise ValueError(f"record {index}: no budget defined for service {record.service!r}")
        indexed.append((record.timestamp, record.service, index, record))
    indexed.sort(key=lambda item: item[:3])
    return [item[3] for item in indexed]


def _ratio(requests: int, retries: int) -> float:
    return retries / requests if requests else 0.0


def _is_over_budget(policy: RetryBudgetPolicy, requests: int, retries: int) -> bool:
    return requests >= policy.min_requests and _ratio(requests, retries) > policy.max_retry_ratio


class _Window:
    """Requests seen in ``(now - window_s, now]`` for one service."""

    def __init__(self, window_s: int) -> None:
        self.window_s = window_s
        self.entries: deque[tuple[int, bool]] = deque()
        self.retries = 0

    def add(self, timestamp: int, is_retry: bool) -> None:
        self.entries.append((timestamp, is_retry))
        self.retries += is_retry

    def advance(self, now: int) -> None:
        while self.entries and self.entries[0][0] <= now - self.window_s:
            _, was_retry = self.entries.popleft()
            self.retries -= was_retry

    @property
    def requests(self) -> int:
        return len(self.entries)


def simulate_circuit(
    records: Iterable[RequestRecord], policies: Mapping[str, RetryBudgetPolicy]
) -> list[CircuitTransition]:
    """Replay records in order and return every circuit open/close transition."""
    _validate_policies(policies)
    windows: dict[str, _Window] = {}
    states: dict[str, str] = {}
    transitions = []
    for record in _ordered(records, policies):
        policy = policies[record.service]
        window = windows.setdefault(record.service, _Window(policy.window_s))
        window.advance(record.timestamp)
        window.add(record.timestamp, record.is_retry)
        current = states.get(record.service, CLOSED)
        target = OPEN if _is_over_budget(policy, window.requests, window.retries) else CLOSED
        if target != current:
            states[record.service] = target
            transitions.append(
                CircuitTransition(
                    service=record.service,
                    timestamp=record.timestamp,
                    from_state=current,
                    to_state=target,
                    requests=window.requests,
                    retries=window.retries,
                    retry_ratio=_ratio(window.requests, window.retries),
                )
            )
    return transitions


def evaluate_retry_budgets(
    records: Iterable[RequestRecord],
    policies: Mapping[str, RetryBudgetPolicy],
    now: int,
) -> list[ServiceBudgetStatus]:
    """Return one status per policy, sorted by service, for the window ending at ``now``.

    Records later than ``now`` are rejected because they cannot have been observed yet.
    """
    _require_int("now", now, 0)
    _validate_policies(policies)
    windows = {service: _Window(policy.window_s) for service, policy in policies.items()}
    for record in _ordered(records, policies):
        if record.timestamp > now:
            raise ValueError(
                f"record for {record.service!r} at {record.timestamp} is after now={now}"
            )
        windows[record.service].add(record.timestamp, record.is_retry)
    statuses = []
    for service in sorted(policies):
        policy = policies[service]
        window = windows[service]
        window.advance(now)
        over = _is_over_budget(policy, window.requests, window.retries)
        statuses.append(
            ServiceBudgetStatus(
                service=service,
                requests=window.requests,
                retries=window.retries,
                retry_ratio=_ratio(window.requests, window.retries),
                max_retry_ratio=policy.max_retry_ratio,
                state=OPEN if over else CLOSED,
            )
        )
    return statuses
