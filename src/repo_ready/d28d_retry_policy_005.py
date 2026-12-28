"""Retry policy evaluation (variant d28d-005).

Decides whether a failed HTTP request should be retried, given its status
code, whether the request is idempotent, how many attempts have been made,
and how much of the caller's deadline budget remains.

Rules, applied in order:

1. The status code must be in ``RetryPolicy.retryable_statuses``.
2. Non-idempotent requests are only retried for statuses in
   ``RetryPolicy.non_idempotent_statuses`` (responses where the server
   signals the request was not processed, such as 429 or 503).
3. The attempt count must be below ``RetryPolicy.max_attempts``.
4. The backoff delay ``base_delay_s * multiplier ** (attempt - 1)``, capped at
   ``max_delay_s``, must be strictly less than the remaining budget.

Wrong types raise ``TypeError`` and out-of-range values raise ``ValueError``.
Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
DEFAULT_NON_IDEMPOTENT_STATUSES = frozenset({425, 429, 503})

_RECORD_FIELDS = frozenset(
    {"request_id", "status", "idempotent", "attempt", "remaining_budget_s"}
)


class RetryReason(StrEnum):
    """Why a retry decision was reached."""

    RETRY = "retry"
    STATUS_NOT_RETRYABLE = "status_not_retryable"
    NOT_IDEMPOTENT = "not_idempotent"
    ATTEMPTS_EXHAUSTED = "attempts_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration for retry decisions; validated on construction."""

    retryable_statuses: frozenset[int] = DEFAULT_RETRYABLE_STATUSES
    non_idempotent_statuses: frozenset[int] = DEFAULT_NON_IDEMPOTENT_STATUSES
    max_attempts: int = 3
    base_delay_s: float = 0.1
    multiplier: float = 2.0
    max_delay_s: float = 10.0

    def __post_init__(self) -> None:
        for name in ("retryable_statuses", "non_idempotent_statuses"):
            statuses = getattr(self, name)
            if not isinstance(statuses, frozenset):
                raise TypeError(f"{name} must be a frozenset")
            for status in statuses:
                _check_status(status, name)
        if not self.non_idempotent_statuses <= self.retryable_statuses:
            raise ValueError(
                "non_idempotent_statuses must be a subset of retryable_statuses"
            )
        _check_int(self.max_attempts, "max_attempts", minimum=1)
        _check_number(self.base_delay_s, "base_delay_s")
        _check_number(self.multiplier, "multiplier")
        _check_number(self.max_delay_s, "max_delay_s")
        if self.multiplier < 1:
            raise ValueError("multiplier must be at least 1")
        if self.max_delay_s < self.base_delay_s:
            raise ValueError("max_delay_s must be at least base_delay_s")

    def backoff_delay(self, attempt: int) -> float:
        """Return the delay in seconds before retrying after ``attempt``."""
        _check_int(attempt, "attempt", minimum=1)
        if self.base_delay_s == 0:
            return 0.0
        try:
            delay = self.base_delay_s * float(self.multiplier) ** (attempt - 1)
        except OverflowError:
            return float(self.max_delay_s)
        return float(min(delay, self.max_delay_s))


@dataclass(frozen=True)
class RetryRequest:
    """A failed request: ``attempt`` counts attempts already made (>= 1)."""

    status: int
    idempotent: bool
    attempt: int
    remaining_budget_s: float
    request_id: str = ""

    def __post_init__(self) -> None:
        _check_status(self.status, "status")
        if not isinstance(self.idempotent, bool):
            raise TypeError("idempotent must be a bool")
        _check_int(self.attempt, "attempt", minimum=1)
        _check_number(self.remaining_budget_s, "remaining_budget_s")
        if not isinstance(self.request_id, str):
            raise TypeError("request_id must be a str")


@dataclass(frozen=True)
class RetryDecision:
    """Outcome for one request; ``delay_s`` is 0.0 unless retrying."""

    request_id: str
    should_retry: bool
    delay_s: float
    reason: RetryReason


def evaluate_retry(policy: RetryPolicy, request: RetryRequest) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    if not isinstance(request, RetryRequest):
        raise TypeError("request must be a RetryRequest")

    if request.status not in policy.retryable_statuses:
        reason = RetryReason.STATUS_NOT_RETRYABLE
    elif not request.idempotent and request.status not in policy.non_idempotent_statuses:
        reason = RetryReason.NOT_IDEMPOTENT
    elif request.attempt >= policy.max_attempts:
        reason = RetryReason.ATTEMPTS_EXHAUSTED
    else:
        delay = policy.backoff_delay(request.attempt)
        if delay < request.remaining_budget_s:
            return RetryDecision(request.request_id, True, delay, RetryReason.RETRY)
        reason = RetryReason.DEADLINE_EXCEEDED
    return RetryDecision(request.request_id, False, 0.0, reason)


def parse_request(record: Mapping[str, object]) -> RetryRequest:
    """Build a :class:`RetryRequest` from a mapping with exactly the known keys."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(record)
    missing = _RECORD_FIELDS - keys
    if missing:
        raise ValueError(f"record is missing fields: {', '.join(sorted(missing))}")
    unknown = keys - _RECORD_FIELDS
    if unknown:
        names = ", ".join(sorted(str(key) for key in unknown))
        raise ValueError(f"record has unknown fields: {names}")
    request_id = record["request_id"]
    if not isinstance(request_id, str):
        raise TypeError("request_id must be a str")
    if not request_id.strip():
        raise ValueError("request_id must be non-empty")
    return RetryRequest(
        status=record["status"],  # type: ignore[arg-type]
        idempotent=record["idempotent"],  # type: ignore[arg-type]
        attempt=record["attempt"],  # type: ignore[arg-type]
        remaining_budget_s=record["remaining_budget_s"],  # type: ignore[arg-type]
        request_id=request_id,
    )


def evaluate_records(
    policy: RetryPolicy, records: Iterable[Mapping[str, object]]
) -> list[RetryDecision]:
    """Evaluate every record and return decisions sorted by ``request_id``.

    Raises ``ValueError`` on duplicate request identifiers.  An empty input
    yields an empty list.
    """
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    requests: dict[str, RetryRequest] = {}
    for record in records:
        request = parse_request(record)
        if request.request_id in requests:
            raise ValueError(f"duplicate request_id: {request.request_id}")
        requests[request.request_id] = request
    return [evaluate_retry(policy, requests[key]) for key in sorted(requests)]


def _check_status(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name}: status codes must be int")
    if not 100 <= value <= 599:
        raise ValueError(f"{name}: status codes must be between 100 and 599")


def _check_int(value: object, name: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
