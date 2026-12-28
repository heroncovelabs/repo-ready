"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library (variant d28f-027).  :func:`evaluate_retry_budgets`
replays request records, given as mappings with:

- ``service``: the service the request was sent to, a non-empty string;
- ``ts``: the request time in whole seconds, a non-negative integer;
- ``retry``: ``True`` when the request was a retry, ``False`` otherwise.

Records are replayed in ``(ts, service, retry)`` order, so the result does not
depend on input order.  After each record the service's window holds its
records with ``ts`` in ``(now - window_s, now]`` and its retry ratio is
``retries / requests`` over that window.  The circuit of a service:

- opens when the window holds at least ``min_requests`` requests and the
  ratio exceeds the service's budget (a ratio equal to the budget is allowed);
- closes when at least ``cooldown_s`` seconds have passed since it opened and
  the ratio is back within the budget, or the window holds fewer than
  ``min_requests`` requests.

Every state change is reported as a :class:`CircuitTransition`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CIRCUIT_STATES",
    "CircuitTransition",
    "RetryBudgetPolicy",
    "RetryBudgetReport",
    "RetryRecord",
    "ServiceBudgetStatus",
    "evaluate_retry_budgets",
    "parse_retry_record",
]

#: Circuit states, closed meaning requests (and retries) are allowed.
CIRCUIT_STATES = ("closed", "open")


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return value


def _require_ratio(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{field} must be between 0 and 1, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Window and circuit settings shared by all services."""

    window_s: int
    min_requests: int = 1
    cooldown_s: int = 0

    def __post_init__(self) -> None:
        _require_int(self.window_s, "window_s", 1)
        _require_int(self.min_requests, "min_requests", 1)
        _require_int(self.cooldown_s, "cooldown_s", 0)


@dataclass(frozen=True)
class RetryRecord:
    """One validated request record."""

    service: str
    ts: int
    retry: bool


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change of ``service`` at ``ts``."""

    service: str
    ts: int
    state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """The window of ``service`` as of its last record ``as_of``."""

    service: str
    as_of: int
    requests: int
    retries: int
    retry_ratio: float
    budget: float
    state: str
    opened_at: int | None


@dataclass(frozen=True)
class RetryBudgetReport:
    """Statuses ordered by service and transitions in replay order."""

    statuses: tuple[ServiceBudgetStatus, ...]
    transitions: tuple[CircuitTransition, ...]


def parse_retry_record(item: Mapping[str, object]) -> RetryRecord:
    """Validate one raw record; raises :class:`ValueError` when malformed."""
    if not isinstance(item, Mapping):
        raise ValueError(f"record must be a mapping, got {item!r}")
    service = item.get("service")
    if not isinstance(service, str) or not service.strip():
        raise ValueError(f"record has no service: {dict(item)!r}")
    ts = _require_int(item.get("ts"), f"{service.strip()} ts", 0)
    retry = item.get("retry")
    if not isinstance(retry, bool):
        raise ValueError(f"{service.strip()} retry must be a bool, got {retry!r}")
    return RetryRecord(service=service.strip(), ts=ts, retry=retry)


class _ServiceWindow:
    def __init__(self, budget: float) -> None:
        self.budget = budget
        self.records: deque[RetryRecord] = deque()
        self.retries = 0
        self.state = "closed"
        self.opened_at: int | None = None

    def add(self, record: RetryRecord, window_s: int) -> None:
        self.records.append(record)
        self.retries += record.retry
        while self.records[0].ts <= record.ts - window_s:
            self.retries -= self.records.popleft().retry

    @property
    def ratio(self) -> float:
        return self.retries / len(self.records)


def evaluate_retry_budgets(
    records: Iterable[Mapping[str, object]],
    budgets: Mapping[str, float],
    policy: RetryBudgetPolicy,
    *,
    default_budget: float | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` and report each service's window and circuit changes.

    ``budgets`` maps service names to their maximum retry ratio in ``[0, 1]``;
    services missing from it use ``default_budget``.  Raises
    :class:`ValueError` for malformed records, invalid budgets, or a service
    with no budget.
    """
    if not isinstance(policy, RetryBudgetPolicy):
        raise ValueError(f"policy must be a RetryBudgetPolicy, got {policy!r}")
    checked: dict[str, float] = {}
    for name, value in budgets.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"budget service name must be a non-empty string, got {name!r}")
        if name.strip() in checked:
            raise ValueError(f"duplicate budget for service {name.strip()!r}")
        checked[name.strip()] = _require_ratio(value, f"budget for {name!r}")
    if default_budget is not None:
        default_budget = _require_ratio(default_budget, "default_budget")

    parsed = sorted(
        (parse_retry_record(item) for item in records),
        key=lambda r: (r.ts, r.service, r.retry),
    )
    windows: dict[str, _ServiceWindow] = {}
    transitions: list[CircuitTransition] = []
    for record in parsed:
        window = windows.get(record.service)
        if window is None:
            budget = checked.get(record.service, default_budget)
            if budget is None:
                raise ValueError(f"no retry budget for service {record.service!r}")
            window = windows[record.service] = _ServiceWindow(budget)
        window.add(record, policy.window_s)

        requests = len(window.records)
        enough = requests >= policy.min_requests
        if window.state == "closed":
            changed = enough and window.ratio > window.budget
        else:
            cooled = record.ts - window.opened_at >= policy.cooldown_s
            changed = cooled and (not enough or window.ratio <= window.budget)
        if changed:
            window.state = "open" if window.state == "closed" else "closed"
            window.opened_at = record.ts if window.state == "open" else None
            transitions.append(
                CircuitTransition(
                    service=record.service,
                    ts=record.ts,
                    state=window.state,
                    requests=requests,
                    retries=window.retries,
                    retry_ratio=window.ratio,
                )
            )

    statuses = tuple(
        ServiceBudgetStatus(
            service=name,
            as_of=window.records[-1].ts,
            requests=len(window.records),
            retries=window.retries,
            retry_ratio=window.ratio,
            budget=window.budget,
            state=window.state,
            opened_at=window.opened_at,
        )
        for name, window in sorted(windows.items())
    )
    return RetryBudgetReport(statuses=statuses, transitions=tuple(transitions))
