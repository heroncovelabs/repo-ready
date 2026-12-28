"""Deterministic retry-policy evaluation (variant d28d-125).

A :class:`RetryPolicy` describes which HTTP status codes may be retried, how
many attempts are allowed and how the exponential backoff delay grows.  Each
failed call is described by a :class:`RetryRequest`::

    RetryRequest(status=503, attempt=1, idempotent=False, remaining_budget_s=2.0)

``evaluate_retry`` returns a :class:`RetryDecision` for one request.  Rules are
applied in a fixed order and the first match wins:

1. statuses below 400 are not errors and are never retried;
2. ``attempt >= max_attempts`` means the attempts are exhausted;
3. statuses outside ``retryable_statuses`` are not retried;
4. non-idempotent requests are only retried for ``non_idempotent_statuses``
   (statuses where the server did not process the request);
5. the backoff delay must fit in the remaining deadline budget.

``evaluate_retries`` applies the policy to a sequence of raw mappings.
Malformed records are skipped and their indices reported rather than raised;
decisions keep input order and the reason counts are sorted by reason.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MIN_STATUS = 100
MAX_STATUS = 599
DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
DEFAULT_NON_IDEMPOTENT_STATUSES = frozenset({425, 429, 503})

REASON_RETRY = "retry"
REASON_NOT_ERROR = "not_error"
REASON_ATTEMPTS_EXHAUSTED = "attempts_exhausted"
REASON_STATUS_NOT_RETRYABLE = "status_not_retryable"
REASON_NOT_IDEMPOTENT = "not_idempotent"
REASON_BUDGET_EXHAUSTED = "budget_exhausted"

_RECORD_FIELDS = ("status", "attempt", "idempotent", "remaining_budget_s")


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _require_number(value: object, name: str, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return float(value)


def _require_status(value: object, name: str) -> int:
    status = _require_int(value, name, MIN_STATUS)
    if status > MAX_STATUS:
        raise ValueError(f"{name} must be <= {MAX_STATUS}")
    return status


def _status_set(values: Iterable[object], name: str) -> frozenset[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of status codes")
    return frozenset(_require_status(value, name) for value in values)


@dataclass(frozen=True)
class RetryPolicy:
    """Validated retry policy; ``max_attempts`` counts the initial call."""

    max_attempts: int = 3
    base_delay_s: float = 0.1
    multiplier: float = 2.0
    max_delay_s: float = 10.0
    retryable_statuses: frozenset[int] = DEFAULT_RETRYABLE_STATUSES
    non_idempotent_statuses: frozenset[int] = DEFAULT_NON_IDEMPOTENT_STATUSES

    def __post_init__(self) -> None:
        _require_int(self.max_attempts, "max_attempts", 1)
        _require_number(self.base_delay_s, "base_delay_s", 0.0)
        _require_number(self.multiplier, "multiplier", 1.0)
        _require_number(self.max_delay_s, "max_delay_s", 0.0)
        if self.max_delay_s < self.base_delay_s:
            raise ValueError("max_delay_s must be >= base_delay_s")
        retryable = _status_set(self.retryable_statuses, "retryable_statuses")
        non_idempotent = _status_set(
            self.non_idempotent_statuses, "non_idempotent_statuses"
        )
        if not non_idempotent <= retryable:
            raise ValueError(
                "non_idempotent_statuses must be a subset of retryable_statuses"
            )
        object.__setattr__(self, "base_delay_s", float(self.base_delay_s))
        object.__setattr__(self, "multiplier", float(self.multiplier))
        object.__setattr__(self, "max_delay_s", float(self.max_delay_s))
        object.__setattr__(self, "retryable_statuses", retryable)
        object.__setattr__(self, "non_idempotent_statuses", non_idempotent)

    def delay_for(self, attempt: int) -> float:
        """Backoff delay before retrying after failed attempt ``attempt``."""
        _require_int(attempt, "attempt", 1)
        if self.base_delay_s == 0.0:
            return 0.0
        exponent = attempt - 1
        # Cap the exponent so huge attempt numbers cannot overflow.
        if self.multiplier > 1.0:
            limit = math.log(self.max_delay_s / self.base_delay_s, self.multiplier)
            exponent = min(exponent, math.ceil(limit))
        return min(self.max_delay_s, self.base_delay_s * self.multiplier**exponent)


@dataclass(frozen=True)
class RetryRequest:
    """One failed (or completed) call awaiting a retry decision."""

    status: int
    attempt: int
    idempotent: bool
    remaining_budget_s: float

    def __post_init__(self) -> None:
        _require_status(self.status, "status")
        _require_int(self.attempt, "attempt", 1)
        if not isinstance(self.idempotent, bool):
            raise TypeError("idempotent must be a bool")
        budget = _require_number(self.remaining_budget_s, "remaining_budget_s", 0.0)
        object.__setattr__(self, "remaining_budget_s", budget)


@dataclass(frozen=True)
class RetryDecision:
    """Outcome for one request; ``delay_s`` is 0.0 unless ``retry`` is true."""

    retry: bool
    reason: str
    delay_s: float = 0.0


@dataclass(frozen=True)
class RetryReport:
    """Result of :func:`evaluate_retries`.

    ``decisions`` pairs each valid record's input index with its decision in
    input order; ``reason_counts`` is sorted by reason name.
    """

    decisions: tuple[tuple[int, RetryDecision], ...]
    reason_counts: tuple[tuple[str, int], ...]
    skipped: tuple[int, ...]


def evaluate_retry(policy: RetryPolicy, request: RetryRequest) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    if not isinstance(request, RetryRequest):
        raise TypeError("request must be a RetryRequest")
    if request.status < 400:
        return RetryDecision(False, REASON_NOT_ERROR)
    if request.attempt >= policy.max_attempts:
        return RetryDecision(False, REASON_ATTEMPTS_EXHAUSTED)
    if request.status not in policy.retryable_statuses:
        return RetryDecision(False, REASON_STATUS_NOT_RETRYABLE)
    if not request.idempotent and request.status not in policy.non_idempotent_statuses:
        return RetryDecision(False, REASON_NOT_IDEMPOTENT)
    delay = policy.delay_for(request.attempt)
    if delay > request.remaining_budget_s:
        return RetryDecision(False, REASON_BUDGET_EXHAUSTED)
    return RetryDecision(True, REASON_RETRY, delay)


def parse_request(record: Mapping[str, Any]) -> RetryRequest:
    """Build a :class:`RetryRequest` from a mapping with exactly the known keys."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    if set(record) != set(_RECORD_FIELDS):
        raise ValueError(f"record must have exactly the keys {', '.join(_RECORD_FIELDS)}")
    return RetryRequest(**{field: record[field] for field in _RECORD_FIELDS})


def evaluate_retries(
    policy: RetryPolicy, records: Sequence[Mapping[str, Any]]
) -> RetryReport:
    """Evaluate every record in ``records``, skipping malformed ones."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    decisions: list[tuple[int, RetryDecision]] = []
    skipped: list[int] = []
    counts: dict[str, int] = {}
    for index, record in enumerate(records):
        try:
            request = parse_request(record)
        except (TypeError, ValueError):
            skipped.append(index)
            continue
        decision = evaluate_retry(policy, request)
        decisions.append((index, decision))
        counts[decision.reason] = counts.get(decision.reason, 0) + 1
    return RetryReport(
        decisions=tuple(decisions),
        reason_counts=tuple(sorted(counts.items())),
        skipped=tuple(skipped),
    )
