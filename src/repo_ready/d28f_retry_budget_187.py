"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request
records, given as mappings with:

- ``service``: the service the request was sent to, a non-empty string;
- ``timestamp``: seconds as a finite, non-negative int or float;
- ``retry``: ``True`` for a retried request, ``False`` for a first attempt.

Each service is checked against its :class:`RetryBudgetPolicy`.  The sliding
window ending at time ``t`` holds the records with timestamps in
``(t - window_s, t]``; its retry ratio is ``retries / requests``.  Records
sharing a timestamp are applied together before the window is evaluated, so
the outcome does not depend on input order.  The circuit transitions:

- ``closed`` -> ``open`` once the window holds at least ``min_requests``
  requests and its retry ratio strictly exceeds ``max_retry_ratio``;
- ``open`` -> ``closed`` once at least ``cooldown_s`` seconds have passed
  since it opened and the window is back within budget.

Service statuses are ordered by name and transitions by timestamp, then
service, so the report is deterministic.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby

__all__ = [
    "CLOSED",
    "OPEN",
    "CircuitTransition",
    "RetryBudgetPolicy",
    "RetryBudgetReport",
    "RetryRecord",
    "ServiceBudgetStatus",
    "evaluate_retry_budgets",
    "parse_record",
]

CLOSED = "closed"
OPEN = "open"


def _require_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Error budget for one service: the retry ratio allowed per window."""

    window_s: float
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: float = 0.0

    def __post_init__(self) -> None:
        if _require_number(self.window_s, "window_s") <= 0:
            raise ValueError(f"window_s must be positive, got {self.window_s!r}")
        ratio = _require_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 <= ratio <= 1:
            raise ValueError(
                f"max_retry_ratio must be between 0 and 1, got {ratio!r}"
            )
        if (
            isinstance(self.min_requests, bool)
            or not isinstance(self.min_requests, int)
            or self.min_requests < 1
        ):
            raise ValueError(
                f"min_requests must be a positive integer, got {self.min_requests!r}"
            )
        if _require_number(self.cooldown_s, "cooldown_s") < 0:
            raise ValueError(
                f"cooldown_s must not be negative, got {self.cooldown_s!r}"
            )


@dataclass(frozen=True)
class RetryRecord:
    """One validated request record."""

    service: str
    timestamp: float
    is_retry: bool


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change and the window that triggered it."""

    service: str
    timestamp: float
    from_state: str
    to_state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """Final circuit state and window of one service after the replay."""

    service: str
    state: str
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    opened_at: float | None


@dataclass(frozen=True)
class RetryBudgetReport:
    """Per-service statuses and every circuit transition, both ordered."""

    services: tuple[ServiceBudgetStatus, ...]
    transitions: tuple[CircuitTransition, ...]


def parse_record(raw: object, index: int = 0) -> RetryRecord:
    """Validate one raw record mapping; ``index`` only labels errors."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {raw!r}")
    service = raw.get("service")
    if not isinstance(service, str) or not service.strip():
        raise ValueError(
            f"record {index}: service must be a non-empty string, got {service!r}"
        )
    if "timestamp" not in raw:
        raise ValueError(f"record {index}: timestamp is required")
    timestamp = _require_number(raw["timestamp"], f"record {index}: timestamp")
    if timestamp < 0:
        raise ValueError(
            f"record {index}: timestamp must not be negative, got {timestamp!r}"
        )
    is_retry = raw.get("retry")
    if not isinstance(is_retry, bool):
        raise ValueError(f"record {index}: retry must be a bool, got {is_retry!r}")
    return RetryRecord(service=service, timestamp=timestamp, is_retry=is_retry)


def _replay(
    service: str, policy: RetryBudgetPolicy, records: list[RetryRecord]
) -> tuple[ServiceBudgetStatus, list[CircuitTransition]]:
    window: deque[RetryRecord] = deque()
    retries = 0
    ratio = 0.0
    state = CLOSED
    opened_at: float | None = None
    transitions: list[CircuitTransition] = []

    for timestamp, batch in groupby(records, key=lambda r: r.timestamp):
        for record in batch:
            window.append(record)
            retries += record.is_retry
        cutoff = timestamp - policy.window_s
        while window[0].timestamp <= cutoff:
            retries -= window.popleft().is_retry
        ratio = retries / len(window)
        over_budget = (
            len(window) >= policy.min_requests and ratio > policy.max_retry_ratio
        )
        if state == CLOSED and over_budget:
            new_state, opened_at = OPEN, timestamp
        elif (
            state == OPEN
            and not over_budget
            and timestamp - opened_at >= policy.cooldown_s
        ):
            new_state, opened_at = CLOSED, None
        else:
            continue
        transitions.append(
            CircuitTransition(
                service=service,
                timestamp=timestamp,
                from_state=state,
                to_state=new_state,
                requests=len(window),
                retries=retries,
                retry_ratio=ratio,
            )
        )
        state = new_state

    status = ServiceBudgetStatus(
        service=service,
        state=state,
        requests=len(window),
        retries=retries,
        retry_ratio=ratio,
        max_retry_ratio=policy.max_retry_ratio,
        opened_at=opened_at,
    )
    return status, transitions


def evaluate_retry_budgets(
    records: Iterable[object],
    policies: Mapping[str, RetryBudgetPolicy],
    *,
    default_policy: RetryBudgetPolicy | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` against each service's policy.

    Services without an entry in ``policies`` use ``default_policy``; a
    record for such a service raises :class:`ValueError` when it is ``None``.
    Every service in ``policies`` is reported, even without records.
    """
    if not isinstance(policies, Mapping):
        raise ValueError(f"policies must be a mapping, got {policies!r}")
    for name, policy in policies.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"policy service must be a non-empty string, got {name!r}")
        if not isinstance(policy, RetryBudgetPolicy):
            raise ValueError(f"policy for {name!r} must be a RetryBudgetPolicy")
    if default_policy is not None and not isinstance(default_policy, RetryBudgetPolicy):
        raise ValueError("default_policy must be a RetryBudgetPolicy or None")

    parsed = [parse_record(raw, index) for index, raw in enumerate(records)]
    for record in parsed:
        if record.service not in policies and default_policy is None:
            raise ValueError(f"no retry budget policy for service {record.service!r}")

    by_service: dict[str, list[RetryRecord]] = {name: [] for name in policies}
    for record in sorted(parsed, key=lambda r: r.timestamp):
        by_service.setdefault(record.service, []).append(record)

    statuses: list[ServiceBudgetStatus] = []
    transitions: list[CircuitTransition] = []
    for service in sorted(by_service):
        policy = policies.get(service, default_policy)
        status, service_transitions = _replay(service, policy, by_service[service])
        statuses.append(status)
        transitions.extend(service_transitions)
    transitions.sort(key=lambda t: (t.timestamp, t.service))
    return RetryBudgetReport(services=tuple(statuses), transitions=tuple(transitions))
