"""Structured retry-policy evaluation (variant d28d-045).

A ``RetryPolicy`` describes which HTTP status codes may be retried, how many
attempts are allowed and how the backoff delay grows.  ``evaluate_retry``
applies it to one ``RetryRequest`` (the outcome of the latest attempt) and
returns a ``RetryDecision``; ``evaluate_records`` does the same for a batch of
plain mappings and returns decisions sorted by request id, so identical input
always yields identical output.

Checks run in a fixed order and the first failing one names the reason:
non-retryable status, non-idempotent request, attempts exhausted, and finally
a backoff delay that would not fit in the remaining deadline budget.

Invalid input raises ``TypeError`` (wrong type) or ``ValueError`` (bad value,
missing or unknown record fields, duplicate request ids).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

MIN_STATUS = 100
MAX_STATUS = 599
DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

REASON_RETRY = "retry"
REASON_NON_RETRYABLE_STATUS = "non_retryable_status"
REASON_NOT_IDEMPOTENT = "not_idempotent"
REASON_ATTEMPTS_EXHAUSTED = "attempts_exhausted"
REASON_DEADLINE_EXCEEDED = "deadline_exceeded"

_REQUIRED_FIELDS = ("request_id", "status", "attempt", "idempotent", "remaining_ms")
_OPTIONAL_FIELDS = ("retry_after_ms",)


@dataclass(frozen=True)
class RetryPolicy:
    """Limits and backoff settings shared by every evaluated request."""

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    retryable_statuses: frozenset[int] = DEFAULT_RETRYABLE_STATUSES
    retry_non_idempotent: bool = False

    def __post_init__(self) -> None:
        _require_int("max_attempts", self.max_attempts, minimum=1)
        _require_int("base_delay_ms", self.base_delay_ms, minimum=0)
        _require_int("max_delay_ms", self.max_delay_ms, minimum=self.base_delay_ms)
        if not isinstance(self.retryable_statuses, (set, frozenset)):
            raise TypeError("retryable_statuses must be a set of ints")
        for status in self.retryable_statuses:
            _require_status(status)
        object.__setattr__(self, "retryable_statuses", frozenset(self.retryable_statuses))
        _require_bool("retry_non_idempotent", self.retry_non_idempotent)

    def backoff_ms(self, attempt: int) -> int:
        """Exponential delay before the attempt after ``attempt``, capped."""
        _require_int("attempt", attempt, minimum=1)
        return min(self.base_delay_ms * 2 ** (attempt - 1), self.max_delay_ms)


@dataclass(frozen=True)
class RetryRequest:
    """Outcome of the latest attempt of one request."""

    request_id: str
    status: int
    attempt: int
    idempotent: bool
    remaining_ms: int
    retry_after_ms: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str):
            raise TypeError("request_id must be a str")
        if not self.request_id.strip():
            raise ValueError("request_id must not be empty")
        _require_status(self.status)
        _require_int("attempt", self.attempt, minimum=1)
        _require_bool("idempotent", self.idempotent)
        _require_int("remaining_ms", self.remaining_ms, minimum=0)
        if self.retry_after_ms is not None:
            _require_int("retry_after_ms", self.retry_after_ms, minimum=0)


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry a request, after how long, and why."""

    request_id: str
    retry: bool
    delay_ms: int
    reason: str


def evaluate_retry(policy: RetryPolicy, request: RetryRequest) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    if not isinstance(request, RetryRequest):
        raise TypeError("request must be a RetryRequest")

    if request.status not in policy.retryable_statuses:
        return _stop(request, REASON_NON_RETRYABLE_STATUS)
    if not request.idempotent and not policy.retry_non_idempotent:
        return _stop(request, REASON_NOT_IDEMPOTENT)
    if request.attempt >= policy.max_attempts:
        return _stop(request, REASON_ATTEMPTS_EXHAUSTED)

    delay = policy.backoff_ms(request.attempt)
    if request.retry_after_ms is not None:
        delay = max(delay, request.retry_after_ms)
    if delay >= request.remaining_ms:
        return _stop(request, REASON_DEADLINE_EXCEEDED)
    return RetryDecision(request.request_id, True, delay, REASON_RETRY)


def parse_request(record: Mapping[str, object]) -> RetryRequest:
    """Build a ``RetryRequest`` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise ValueError(f"record is missing fields: {', '.join(missing)}")
    unknown = sorted(str(key) for key in record if key not in _REQUIRED_FIELDS + _OPTIONAL_FIELDS)
    if unknown:
        raise ValueError(f"record has unknown fields: {', '.join(unknown)}")
    return RetryRequest(**record)  # type: ignore[arg-type]


def evaluate_records(
    policy: RetryPolicy, records: Iterable[Mapping[str, object]]
) -> list[RetryDecision]:
    """Evaluate every record and return the decisions sorted by request id."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")
    requests: dict[str, RetryRequest] = {}
    for index, record in enumerate(records):
        try:
            request = parse_request(record)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
        if request.request_id in requests:
            raise ValueError(f"record {index}: duplicate request_id {request.request_id!r}")
        requests[request.request_id] = request
    return [evaluate_retry(policy, requests[key]) for key in sorted(requests)]


def _stop(request: RetryRequest, reason: str) -> RetryDecision:
    return RetryDecision(request.request_id, False, 0, reason)


def _require_int(name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _require_status(status: object) -> None:
    if isinstance(status, bool) or not isinstance(status, int):
        raise TypeError("status must be an int")
    if not MIN_STATUS <= status <= MAX_STATUS:
        raise ValueError(f"status must be between {MIN_STATUS} and {MAX_STATUS}, got {status}")
