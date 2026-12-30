"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service has a :class:`BudgetPolicy`: a window length, the highest retry
ratio it tolerates, the minimum number of requests before the ratio counts,
and a cooldown before an open circuit may close again.  :func:`evaluate`
replays :class:`RequestRecord` values in timestamp order and reports every
:class:`CircuitTransition` plus a final :class:`ServiceStatus` per service.

Window semantics: at time ``t`` the window holds the records with
``t - window_s < timestamp <= t``.  A service is evaluated once per distinct
timestamp of its own records (after all records at that timestamp are
counted) and once more at ``now``, so the result never depends on the input
order of records that share a timestamp.

* A closed circuit opens when the window holds at least ``min_requests``
  requests and ``retries / total > max_retry_ratio``.
* An open circuit closes once at least ``cooldown_s`` seconds have passed since
  it opened and the window is no longer over budget (fewer than
  ``min_requests`` requests also counts as within budget).

Outputs are sorted by ``(timestamp, service)`` for transitions and by service
for statuses.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}")
_RECORD_KEYS = frozenset({"service", "timestamp", "is_retry"})

CircuitState = Literal["open", "closed"]


class RetryBudgetError(ValueError):
    """Raised for malformed policies, records or evaluation arguments."""


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not _SERVICE_RE.fullmatch(value):
        raise RetryBudgetError(f"invalid service name: {value!r}")
    return value


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryBudgetError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise RetryBudgetError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class BudgetPolicy:
    """Retry budget for one service."""

    service: str
    window_s: int
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: int = 0

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("window_s", self.window_s, 1)
        _check_int("min_requests", self.min_requests, 1)
        _check_int("cooldown_s", self.cooldown_s, 0)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise RetryBudgetError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise RetryBudgetError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for a service; ``is_retry`` marks a retry attempt."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise RetryBudgetError(f"is_retry must be a bool, got {self.is_retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit changing state at ``timestamp`` with the window ratio then."""

    service: str
    timestamp: int
    state: CircuitState
    total: int
    retries: int


@dataclass(frozen=True)
class ServiceStatus:
    """Window counts and circuit state of a service at the evaluation time."""

    service: str
    total: int
    retries: int
    ratio: float
    circuit_open: bool
    opened_at: int | None


@dataclass(frozen=True)
class BudgetReport:
    """Result of :func:`evaluate`."""

    now: int
    transitions: tuple[CircuitTransition, ...]
    statuses: tuple[ServiceStatus, ...]


def parse_record(raw: Mapping[str, object]) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the record keys."""
    if not isinstance(raw, Mapping):
        raise RetryBudgetError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise RetryBudgetError(f"record keys mismatch: missing={missing} extra={extra}")
    return RequestRecord(
        service=raw["service"],  # type: ignore[arg-type]
        timestamp=raw["timestamp"],  # type: ignore[arg-type]
        is_retry=raw["is_retry"],  # type: ignore[arg-type]
    )


class _Tracker:
    """Sliding window and circuit state for one service."""

    def __init__(self, policy: BudgetPolicy) -> None:
        self.policy = policy
        self.window: deque[tuple[int, bool]] = deque()
        self.retries = 0
        self.opened_at: int | None = None
        # Compare exactly against the ratio as written, so 3 of 10 is not over 0.3.
        self.limit = Fraction(repr(policy.max_retry_ratio))

    def add(self, record: RequestRecord) -> None:
        self.window.append((record.timestamp, record.is_retry))
        self.retries += record.is_retry

    def step(self, now: int) -> CircuitTransition | None:
        cutoff = now - self.policy.window_s
        while self.window and self.window[0][0] <= cutoff:
            _, was_retry = self.window.popleft()
            self.retries -= was_retry
        total = len(self.window)
        over = total >= self.policy.min_requests and self.retries > self.limit * total
        if self.opened_at is None and over:
            self.opened_at = now
            return CircuitTransition(self.policy.service, now, "open", total, self.retries)
        if (
            self.opened_at is not None
            and not over
            and now - self.opened_at >= self.policy.cooldown_s
        ):
            self.opened_at = None
            return CircuitTransition(self.policy.service, now, "closed", total, self.retries)
        return None

    def status(self) -> ServiceStatus:
        total = len(self.window)
        return ServiceStatus(
            service=self.policy.service,
            total=total,
            retries=self.retries,
            ratio=self.retries / total if total else 0.0,
            circuit_open=self.opened_at is not None,
            opened_at=self.opened_at,
        )


def evaluate(
    records: Iterable[RequestRecord],
    policies: Iterable[BudgetPolicy],
    now: int | None = None,
) -> BudgetReport:
    """Replay ``records`` against ``policies`` and report circuit transitions.

    ``now`` defaults to the latest record timestamp (``0`` with no records)
    and must not precede any record.  Every record's service needs a policy;
    policies without records yield an empty, closed status.
    """
    trackers: dict[str, _Tracker] = {}
    for policy in policies:
        if not isinstance(policy, BudgetPolicy):
            raise RetryBudgetError(f"expected BudgetPolicy, got {type(policy).__name__}")
        if policy.service in trackers:
            raise RetryBudgetError(f"duplicate policy for service {policy.service!r}")
        trackers[policy.service] = _Tracker(policy)

    ordered: list[RequestRecord] = []
    for record in records:
        if not isinstance(record, RequestRecord):
            raise RetryBudgetError(f"expected RequestRecord, got {type(record).__name__}")
        if record.service not in trackers:
            raise RetryBudgetError(f"no policy for service {record.service!r}")
        ordered.append(record)
    ordered.sort(key=lambda r: (r.timestamp, r.service))

    latest = ordered[-1].timestamp if ordered else 0
    if now is None:
        now = latest
    else:
        _check_int("now", now, 0)
        if now < latest:
            raise RetryBudgetError(f"now={now} precedes latest record timestamp {latest}")

    transitions: list[CircuitTransition] = []
    for index, record in enumerate(ordered):
        tracker = trackers[record.service]
        tracker.add(record)
        following = ordered[index + 1] if index + 1 < len(ordered) else None
        if following is None or (following.timestamp, following.service) != (
            record.timestamp,
            record.service,
        ):
            transition = tracker.step(record.timestamp)
            if transition is not None:
                transitions.append(transition)

    for service in sorted(trackers):
        transition = trackers[service].step(now)
        if transition is not None:
            transitions.append(transition)
    transitions.sort(key=lambda t: (t.timestamp, t.service))

    return BudgetReport(
        now=now,
        transitions=tuple(transitions),
        statuses=tuple(trackers[s].status() for s in sorted(trackers)),
    )
