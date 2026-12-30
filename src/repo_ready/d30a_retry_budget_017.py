"""Retry budget: sliding-window retry ratios against per-service error budgets.

Each request observation is a :class:`RequestRecord` naming a service, an
integer timestamp in seconds, and whether the request was a retry.  For every
service, :func:`evaluate_retry_budget` keeps the observations inside a sliding
window of ``window_s`` seconds (the half-open interval ``(now - window_s,
now]``) and computes the retry ratio ``retries / requests``.

The circuit for a service opens when, after an observation, the window holds at
least ``min_requests`` requests and the retry ratio strictly exceeds
``max_retry_ratio``.  An open circuit closes once at least ``cooldown_s``
seconds have passed since it opened and the retry ratio is back within budget.

Records are processed in a deterministic order: by timestamp, then service
name, then input position, so the same records always yield the same
transitions regardless of how the input was ordered.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

CircuitState = Literal["closed", "open"]

_SERVICE_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_RECORD_KEYS = frozenset({"service", "timestamp", "is_retry"})


def _require_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _require_service(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not _SERVICE_RE.fullmatch(value):
        raise ValueError(
            f"{name} must be 1-64 chars of lowercase letters, digits, '.', '_' or '-'"
            " starting with a letter or digit"
        )


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Error budget for one service."""

    window_s: int
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: int = 0

    def __post_init__(self) -> None:
        _require_int("window_s", self.window_s, 1)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("max_retry_ratio must be a number")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        _require_int("min_requests", self.min_requests, 1)
        _require_int("cooldown_s", self.cooldown_s, 0)


@dataclass(frozen=True)
class RequestRecord:
    """One observed request for a service."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _require_service("service", self.service)
        _require_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state caused by the record at ``timestamp``."""

    service: str
    timestamp: int
    state: CircuitState
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceSnapshot:
    """Final window contents and circuit state for one service."""

    service: str
    state: CircuitState
    requests: int
    retries: int
    retry_ratio: float
    opened_at: int | None


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in processing order and snapshots sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceSnapshot, ...]


def parse_record(raw: object) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the record keys.

    Raises ``TypeError`` for a non-mapping or wrongly typed field and
    ``ValueError`` for missing or unexpected keys or out-of-range values.
    """
    if not isinstance(raw, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(raw)
    missing = sorted(_RECORD_KEYS - keys)
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(missing)}")
    unexpected = keys - _RECORD_KEYS
    if unexpected:
        raise ValueError(f"record has {len(unexpected)} unexpected key(s)")
    return RequestRecord(
        service=raw["service"], timestamp=raw["timestamp"], is_retry=raw["is_retry"]
    )


def parse_records(raw_records: Iterable[object]) -> list[RequestRecord]:
    """Parse every mapping in ``raw_records``; errors name the failing index."""
    if isinstance(raw_records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    records = []
    for index, raw in enumerate(raw_records):
        try:
            records.append(parse_record(raw))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return records


class _ServiceWindow:
    def __init__(self, policy: RetryBudgetPolicy) -> None:
        self.policy = policy
        self.entries: deque[tuple[int, bool]] = deque()
        self.retries = 0
        self.state: CircuitState = "closed"
        self.opened_at: int | None = None

    def observe(self, timestamp: int, is_retry: bool) -> None:
        self.entries.append((timestamp, is_retry))
        self.retries += is_retry
        horizon = timestamp - self.policy.window_s
        while self.entries[0][0] <= horizon:
            _, evicted_retry = self.entries.popleft()
            self.retries -= evicted_retry

    @property
    def ratio(self) -> float:
        return self.retries / len(self.entries) if self.entries else 0.0

    def next_state(self, timestamp: int) -> CircuitState:
        over_budget = self.ratio > self.policy.max_retry_ratio
        if self.state == "closed":
            if over_budget and len(self.entries) >= self.policy.min_requests:
                return "open"
            return "closed"
        assert self.opened_at is not None
        if not over_budget and timestamp - self.opened_at >= self.policy.cooldown_s:
            return "closed"
        return "open"


def evaluate_retry_budget(
    records: Iterable[RequestRecord],
    policies: Mapping[str, RetryBudgetPolicy],
    default_policy: RetryBudgetPolicy | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` against ``policies`` and report circuit transitions.

    Services without an entry in ``policies`` use ``default_policy``; a
    ``ValueError`` is raised when neither applies.  Every service named in
    ``policies`` or seen in ``records`` gets a snapshot, so empty input yields
    closed snapshots for the configured services and no transitions.
    """
    if not isinstance(policies, Mapping):
        raise TypeError("policies must be a mapping")
    for service, policy in policies.items():
        _require_service("policy service", service)
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError("policies values must be RetryBudgetPolicy")
    if default_policy is not None and not isinstance(default_policy, RetryBudgetPolicy):
        raise TypeError("default_policy must be a RetryBudgetPolicy or None")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of RequestRecord")

    indexed = []
    for index, record in enumerate(records):
        if not isinstance(record, RequestRecord):
            raise TypeError(f"record {index}: must be a RequestRecord")
        indexed.append((record.timestamp, record.service, index, record))
    indexed.sort(key=lambda item: item[:3])

    windows = {service: _ServiceWindow(policy) for service, policy in policies.items()}
    transitions: list[CircuitTransition] = []
    for timestamp, service, _, record in indexed:
        window = windows.get(service)
        if window is None:
            if default_policy is None:
                raise ValueError(f"no policy for service {service!r}")
            window = windows[service] = _ServiceWindow(default_policy)
        window.observe(timestamp, record.is_retry)
        state = window.next_state(timestamp)
        if state == window.state:
            continue
        window.state = state
        window.opened_at = timestamp if state == "open" else None
        transitions.append(
            CircuitTransition(
                service=service,
                timestamp=timestamp,
                state=state,
                requests=len(window.entries),
                retries=window.retries,
                retry_ratio=window.ratio,
            )
        )

    snapshots = tuple(
        ServiceSnapshot(
            service=service,
            state=window.state,
            requests=len(window.entries),
            retries=window.retries,
            retry_ratio=window.ratio,
            opened_at=window.opened_at,
        )
        for service, window in sorted(windows.items())
    )
    return RetryBudgetReport(transitions=tuple(transitions), services=snapshots)
