"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service has a retry budget: the largest share of requests inside a
sliding time window that may be retries.  Records are replayed in a
deterministic order (timestamp, then service, then input position).  After
each record the service's window is recomputed; when the retry ratio exceeds
the budget (and enough requests were seen) the circuit opens, and once the
cooldown has elapsed and the ratio is back within budget it closes again.

Ratios are compared exactly with :class:`fractions.Fraction`, so a ratio that
equals the budget never opens the circuit because of float rounding.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

STATE_CLOSED = "closed"
STATE_OPEN = "open"

_SERVICE_RE = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _validate_service(service: object) -> str:
    if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
        raise ValueError(f"invalid service name: {service!r}")
    return service


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Budget for one service.

    ``window_s``: sliding window length in seconds (> 0); a record at ``t``
    covers records with timestamps in ``(t - window_s, t]``.
    ``max_retry_ratio``: allowed retries / requests, within ``[0, 1]``.
    ``min_requests``: requests needed in the window before the circuit may open.
    ``cooldown_s``: minimum seconds an open circuit stays open (>= 0).
    """

    window_s: int
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: int = 0

    def __post_init__(self) -> None:
        if not _is_int(self.window_s) or self.window_s <= 0:
            raise ValueError(f"window_s must be a positive int: {self.window_s!r}")
        ratio = self.max_retry_ratio
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio)
            or not 0 <= ratio <= 1
        ):
            raise ValueError(f"max_retry_ratio must be within [0, 1]: {ratio!r}")
        if not _is_int(self.min_requests) or self.min_requests < 1:
            raise ValueError(f"min_requests must be an int >= 1: {self.min_requests!r}")
        if not _is_int(self.cooldown_s) or self.cooldown_s < 0:
            raise ValueError(f"cooldown_s must be an int >= 0: {self.cooldown_s!r}")

    @property
    def budget(self) -> Fraction:
        """The budget as an exact fraction of its decimal representation."""
        return Fraction(str(self.max_retry_ratio))


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for ``service`` at ``timestamp`` (whole seconds)."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _validate_service(self.service)
        if not _is_int(self.timestamp) or self.timestamp < 0:
            raise ValueError(f"timestamp must be a non-negative int: {self.timestamp!r}")
        if not isinstance(self.is_retry, bool):
            raise ValueError(f"is_retry must be a bool: {self.is_retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state caused by the record at ``timestamp``."""

    service: str
    timestamp: int
    state: str
    requests: int
    retries: int

    @property
    def retry_ratio(self) -> float:
        return self.retries / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """Circuit state and window counts as of the service's last record."""

    service: str
    requests: int
    retries: int
    state: str
    max_retry_ratio: float

    @property
    def retry_ratio(self) -> float:
        return self.retries / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class RetryBudgetReport:
    """Per-service statuses (sorted by service) and transitions in replay order."""

    statuses: tuple[ServiceBudgetStatus, ...]
    transitions: tuple[CircuitTransition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        return tuple(s.service for s in self.statuses if s.state == STATE_OPEN)


def parse_record(raw: object) -> RequestRecord:
    """Build a record from a mapping with exactly ``service``, ``timestamp``, ``retry``."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"record must be a mapping: {raw!r}")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"record keys mismatch: missing={missing} extra={extra}")
    return RequestRecord(raw["service"], raw["timestamp"], raw["retry"])


def parse_records(raws: Iterable[object]) -> list[RequestRecord]:
    """Parse every raw record, reporting the index of the first malformed one."""
    records = []
    for index, raw in enumerate(raws):
        try:
            records.append(parse_record(raw))
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from exc
    return records


class _ServiceState:
    def __init__(self, policy: RetryBudgetPolicy) -> None:
        self.policy = policy
        self.budget = policy.budget
        self.window: deque[RequestRecord] = deque()
        self.retries = 0
        self.state = STATE_CLOSED
        self.opened_at = 0

    def observe(self, record: RequestRecord) -> str | None:
        """Add ``record`` to the window; return the new state if it changed."""
        self.window.append(record)
        self.retries += record.is_retry
        horizon = record.timestamp - self.policy.window_s
        while self.window[0].timestamp <= horizon:
            self.retries -= self.window.popleft().is_retry

        requests = len(self.window)
        within_budget = Fraction(self.retries, requests) <= self.budget
        if self.state == STATE_CLOSED:
            if requests >= self.policy.min_requests and not within_budget:
                self.state = STATE_OPEN
                self.opened_at = record.timestamp
                return STATE_OPEN
        elif within_budget and record.timestamp - self.opened_at >= self.policy.cooldown_s:
            self.state = STATE_CLOSED
            return STATE_CLOSED
        return None


def evaluate_retry_budgets(
    records: Iterable[RequestRecord],
    policies: Mapping[str, RetryBudgetPolicy],
    default_policy: RetryBudgetPolicy | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` against per-service ``policies``.

    Services without an entry in ``policies`` use ``default_policy``; if that
    is ``None`` such a record raises :class:`ValueError`.  Empty input yields
    an empty report.
    """
    if not isinstance(policies, Mapping):
        raise ValueError("policies must be a mapping of service to RetryBudgetPolicy")
    for service, policy in policies.items():
        _validate_service(service)
        if not isinstance(policy, RetryBudgetPolicy):
            raise ValueError(f"policy for {service!r} must be a RetryBudgetPolicy")
    if default_policy is not None and not isinstance(default_policy, RetryBudgetPolicy):
        raise ValueError("default_policy must be a RetryBudgetPolicy or None")

    indexed = []
    for index, record in enumerate(records):
        if not isinstance(record, RequestRecord):
            raise ValueError(f"record {index} must be a RequestRecord: {record!r}")
        indexed.append((record.timestamp, record.service, index, record))
    indexed.sort(key=lambda item: item[:3])

    states: dict[str, _ServiceState] = {}
    transitions = []
    for _, service, _, record in indexed:
        state = states.get(service)
        if state is None:
            policy = policies.get(service, default_policy)
            if policy is None:
                raise ValueError(f"no retry budget policy for service {service!r}")
            state = states[service] = _ServiceState(policy)
        changed = state.observe(record)
        if changed is not None:
            transitions.append(
                CircuitTransition(
                    service=service,
                    timestamp=record.timestamp,
                    state=changed,
                    requests=len(state.window),
                    retries=state.retries,
                )
            )

    statuses = tuple(
        ServiceBudgetStatus(
            service=service,
            requests=len(state.window),
            retries=state.retries,
            state=state.state,
            max_retry_ratio=state.policy.max_retry_ratio,
        )
        for service, state in sorted(states.items())
    )
    return RetryBudgetReport(statuses=statuses, transitions=tuple(transitions))
