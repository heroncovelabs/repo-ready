"""Sliding-window retry budgets with circuit-open transitions (variant d28f-157).

:func:`evaluate_retry_budgets` replays :class:`RequestRecord` items against one
:class:`RetryBudgetPolicy` per service.  All times are whole seconds.

- The window at time ``t`` holds the attempts in ``(t - window_seconds, t]``,
  and its retry ratio is retries divided by all attempts.
- A closed circuit opens when the window holds at least ``min_requests``
  attempts and the ratio is strictly greater than ``max_retry_ratio``.
- An open circuit closes at exactly ``opened_at + cooldown_seconds`` with an
  empty window.  Attempts seen while it is open are counted as rejected and
  never enter the window.
- Records sharing a service and timestamp are applied together before the
  ratio is checked, so the result never depends on input order.

Invalid input raises :class:`RetryBudgetError`.  Only the standard library is
used.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CLOSED",
    "OPEN",
    "CircuitTransition",
    "RequestRecord",
    "RetryBudgetError",
    "RetryBudgetPolicy",
    "ServiceBudgetReport",
    "evaluate_retry_budgets",
]

CLOSED = "closed"
OPEN = "open"


class RetryBudgetError(ValueError):
    """Raised when a policy, record or argument is invalid."""


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """The retry budget of one service."""

    service: str
    max_retry_ratio: float
    window_seconds: int
    cooldown_seconds: int
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise RetryBudgetError("max_retry_ratio must be a number")
        # NaN fails this comparison too.
        if not 0 <= ratio <= 1:
            raise RetryBudgetError("max_retry_ratio must be between 0 and 1")
        _check_int("window_seconds", self.window_seconds, 1)
        _check_int("cooldown_seconds", self.cooldown_seconds, 1)
        _check_int("min_requests", self.min_requests, 1)


@dataclass(frozen=True)
class RequestRecord:
    """One attempt against a service; ``is_retry`` marks a retried request."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise RetryBudgetError("is_retry must be a bool")


@dataclass(frozen=True)
class CircuitTransition:
    """A change to ``state`` at ``timestamp``.

    ``requests`` and ``retries`` are the window counts that opened the circuit;
    both are zero when it closes.
    """

    timestamp: int
    state: str
    requests: int
    retries: int


@dataclass(frozen=True)
class ServiceBudgetReport:
    """State of one service at the evaluation time.

    ``requests``, ``retries`` and ``retry_ratio`` describe the window at that
    time; ``rejected`` counts all attempts seen while the circuit was open.
    """

    service: str
    state: str
    requests: int
    retries: int
    retry_ratio: float
    rejected: int
    transitions: tuple[CircuitTransition, ...]


def evaluate_retry_budgets(
    policies: Iterable[RetryBudgetPolicy],
    records: Iterable[RequestRecord],
    as_of: int | None = None,
) -> tuple[ServiceBudgetReport, ...]:
    """Return one report per policy, sorted by service name.

    ``as_of`` is the evaluation time; it defaults to the latest timestamp of all
    records and must not be earlier than it.  Duplicate policies and records
    for a service without a policy are errors.
    """
    by_service: dict[str, RetryBudgetPolicy] = {}
    for policy in _items("policies", policies, RetryBudgetPolicy):
        if policy.service in by_service:
            raise RetryBudgetError(f"duplicate policy for service {policy.service!r}")
        by_service[policy.service] = policy

    # service -> timestamp -> [requests, retries]
    batches: dict[str, dict[int, list[int]]] = {name: {} for name in by_service}
    latest = 0
    for record in _items("records", records, RequestRecord):
        if record.service not in batches:
            raise RetryBudgetError(f"no policy for service {record.service!r}")
        counts = batches[record.service].setdefault(record.timestamp, [0, 0])
        counts[0] += 1
        counts[1] += record.is_retry
        latest = max(latest, record.timestamp)

    if as_of is None:
        as_of = latest
    else:
        _check_int("as_of", as_of, 0)
        if as_of < latest:
            raise RetryBudgetError("as_of must not be earlier than the latest record")

    return tuple(
        _replay(by_service[name], batches[name], as_of) for name in sorted(by_service)
    )


def _replay(
    policy: RetryBudgetPolicy, batches: dict[int, list[int]], as_of: int
) -> ServiceBudgetReport:
    window: deque[tuple[int, int, int]] = deque()
    transitions: list[CircuitTransition] = []
    requests = retries = rejected = 0
    closes_at: int | None = None  # set only while the circuit is open

    def advance(now: int) -> None:
        nonlocal requests, retries, closes_at
        if closes_at is not None and now >= closes_at:
            transitions.append(CircuitTransition(closes_at, CLOSED, 0, 0))
            closes_at = None
            window.clear()
            requests = retries = 0
        while window and window[0][0] <= now - policy.window_seconds:
            _, old_requests, old_retries = window.popleft()
            requests -= old_requests
            retries -= old_retries

    for timestamp, (count, retried) in sorted(batches.items()):
        advance(timestamp)
        if closes_at is not None:
            rejected += count
            continue
        window.append((timestamp, count, retried))
        requests += count
        retries += retried
        if requests >= policy.min_requests and retries / requests > policy.max_retry_ratio:
            transitions.append(CircuitTransition(timestamp, OPEN, requests, retries))
            closes_at = timestamp + policy.cooldown_seconds

    advance(as_of)
    return ServiceBudgetReport(
        service=policy.service,
        state=CLOSED if closes_at is None else OPEN,
        requests=requests,
        retries=retries,
        retry_ratio=retries / requests if requests else 0.0,
        rejected=rejected,
        transitions=tuple(transitions),
    )


def _items(name: str, values: object, kind: type) -> list:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise RetryBudgetError(f"{name} must be an iterable of {kind.__name__}")
    items = list(values)
    if not all(isinstance(item, kind) for item in items):
        raise RetryBudgetError(f"{name} must contain only {kind.__name__} items")
    return items


def _check_service(service: object) -> None:
    if not isinstance(service, str) or not service or service != service.strip():
        raise RetryBudgetError(
            "service must be a non-empty string without surrounding whitespace"
        )


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RetryBudgetError(f"{name} must be an integer of at least {minimum}")
