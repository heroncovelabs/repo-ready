"""Track sliding-window retry ratios against per-service retry budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request
records, given as mappings with:

- ``service``: the service the request was sent to, a non-empty string
  without surrounding whitespace;
- ``timestamp``: whole seconds since an arbitrary epoch, an ``int >= 0``;
- ``retry``: ``True`` when the request was a retry, a ``bool``.

Every service needs a :class:`RetryBudget`.  At each distinct timestamp of a
service its window holds the requests with ``t - window_s < timestamp <= t``,
and the retry ratio is ``retries / requests`` over that window.  The circuit
is open while the window has at least ``min_requests`` requests and the ratio
is strictly above ``max_retry_ratio``; otherwise it is closed.  Circuits start
closed, and each change of state is reported as a :class:`CircuitTransition`.

Records are evaluated per timestamp rather than one by one, so the order of
records within a timestamp does not matter, and transitions are returned
ordered by timestamp, then service, so the output is deterministic.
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
    "RequestRecord",
    "RetryBudget",
    "evaluate_retry_budgets",
]

OPEN = "open"
CLOSED = "closed"


def _require_service(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(
            f"{field} must be a non-empty string without surrounding whitespace, got {value!r}"
        )
    return value


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """The retry budget of one service.

    ``max_retry_ratio`` is the highest tolerated share of retries in
    ``[0, 1]``, ``window_s`` the window length in seconds and
    ``min_requests`` the number of requests a window needs before the
    circuit may open.
    """

    service: str
    max_retry_ratio: float
    window_s: int
    min_requests: int = 1

    def __post_init__(self) -> None:
        _require_service(self.service, "service")
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        _require_int(self.window_s, "window_s", 1)
        _require_int(self.min_requests, "min_requests", 1)


@dataclass(frozen=True)
class RequestRecord:
    """One validated request."""

    service: str
    timestamp: int
    retry: bool


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit changing ``state`` at ``timestamp``, with its window counts."""

    service: str
    timestamp: int
    state: str
    requests: int
    retries: int
    retry_ratio: float


def _record(item: object) -> RequestRecord:
    if not isinstance(item, Mapping):
        raise ValueError(f"record must be a mapping, got {item!r}")
    retry = item.get("retry")
    if not isinstance(retry, bool):
        raise ValueError(f"record retry must be a bool, got {retry!r}")
    return RequestRecord(
        service=_require_service(item.get("service"), "record service"),
        timestamp=_require_int(item.get("timestamp"), "record timestamp", 0),
        retry=retry,
    )


def _index_budgets(budgets: Iterable[RetryBudget]) -> dict[str, RetryBudget]:
    indexed: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budget must be a RetryBudget, got {budget!r}")
        if budget.service in indexed:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        indexed[budget.service] = budget
    return indexed


def _service_transitions(
    budget: RetryBudget, records: list[RequestRecord]
) -> list[CircuitTransition]:
    window: deque[RequestRecord] = deque()
    retries = 0
    state = CLOSED
    transitions = []
    for timestamp, batch in groupby(records, key=lambda r: r.timestamp):
        for record in batch:
            window.append(record)
            retries += record.retry
        while window[0].timestamp <= timestamp - budget.window_s:
            retries -= window.popleft().retry
        ratio = retries / len(window)
        over_budget = len(window) >= budget.min_requests and ratio > budget.max_retry_ratio
        new_state = OPEN if over_budget else CLOSED
        if new_state != state:
            state = new_state
            transitions.append(
                CircuitTransition(
                    service=budget.service,
                    timestamp=timestamp,
                    state=state,
                    requests=len(window),
                    retries=retries,
                    retry_ratio=ratio,
                )
            )
    return transitions


def evaluate_retry_budgets(
    records: Iterable[Mapping[str, object]], budgets: Iterable[RetryBudget]
) -> list[CircuitTransition]:
    """Return the circuit transitions of ``records`` against ``budgets``.

    Raises :class:`ValueError` when a record is malformed or names a service
    without a budget, or when ``budgets`` holds a non-budget or a duplicate.
    """
    indexed = _index_budgets(budgets)
    by_service: dict[str, list[RequestRecord]] = {}
    for item in records:
        record = _record(item)
        if record.service not in indexed:
            raise ValueError(f"no retry budget for service {record.service!r}")
        by_service.setdefault(record.service, []).append(record)

    transitions = []
    for service, service_records in by_service.items():
        service_records.sort(key=lambda r: r.timestamp)
        transitions += _service_transitions(indexed[service], service_records)
    return sorted(transitions, key=lambda t: (t.timestamp, t.service))
