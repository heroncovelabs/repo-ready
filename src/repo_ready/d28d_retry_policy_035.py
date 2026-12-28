"""Evaluate structured retry policies for failed HTTP requests (variant d28d-035).

Pure standard library.  A :class:`RetryPolicy` describes which HTTP status
codes may be retried, how many attempts are allowed and how long to back off
between them.  :func:`evaluate_retry` decides for one :class:`RetryRequest`
whether another attempt should be made; :func:`evaluate_retries` does the same
for raw mapping records with:

- ``request_id``: non-empty string identifying the request, required;
- ``status``: HTTP status code of the last attempt (100-599), required;
- ``idempotent``: whether the request may safely be repeated, required;
- ``attempt``: number of attempts made so far (1 or more), required;
- ``remaining_ms``: milliseconds left in the request's deadline budget, required.

Rules are applied in this order, and the first match is the decision reason:

- ``not_an_error``: the status is below 400, so there is nothing to retry;
- ``status_not_retryable``: the status is not in the policy's retryable set;
- ``not_idempotent``: the request is not idempotent and the status does not
  guarantee the server left it unprocessed;
- ``attempts_exhausted``: ``attempt`` already reached ``max_attempts``;
- ``deadline_exceeded``: the back-off delay would use up the remaining budget;
- ``retry``: another attempt should be made after ``delay_ms``.

Back-off is exponential without jitter, so results are deterministic:
``min(max_delay_ms, base_delay_ms * multiplier ** (attempt - 1))``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_RETRYABLE_STATUSES",
    "DEFAULT_UNPROCESSED_STATUSES",
    "REASONS",
    "RetryDecision",
    "RetryPolicy",
    "RetryRequest",
    "backoff_delay_ms",
    "evaluate_retries",
    "evaluate_retry",
]

#: Transient statuses that are commonly worth retrying.
DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

#: Statuses meaning the server did not process the request, so even
#: non-idempotent requests may be retried.
DEFAULT_UNPROCESSED_STATUSES = frozenset({425, 429, 503})

#: Every decision reason, in rule order.
REASONS = (
    "not_an_error",
    "status_not_retryable",
    "not_idempotent",
    "attempts_exhausted",
    "deadline_exceeded",
    "retry",
)

_MIN_STATUS = 100
_MAX_STATUS = 599


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_status(value: object, name: str) -> int:
    status = _check_int(value, name, _MIN_STATUS)
    if status > _MAX_STATUS:
        raise ValueError(f"{name} must be <= {_MAX_STATUS}, got {status}")
    return status


@dataclass(frozen=True)
class RetryPolicy:
    """Limits and back-off settings shared by every evaluated request."""

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    multiplier: int = 2
    retryable_statuses: frozenset[int] = field(default=DEFAULT_RETRYABLE_STATUSES)
    unprocessed_statuses: frozenset[int] = field(default=DEFAULT_UNPROCESSED_STATUSES)

    def __post_init__(self) -> None:
        _check_int(self.max_attempts, "max_attempts", 1)
        _check_int(self.base_delay_ms, "base_delay_ms", 0)
        _check_int(self.max_delay_ms, "max_delay_ms", self.base_delay_ms)
        _check_int(self.multiplier, "multiplier", 1)
        for name in ("retryable_statuses", "unprocessed_statuses"):
            statuses = getattr(self, name)
            if not isinstance(statuses, frozenset):
                raise ValueError(f"{name} must be a frozenset, got {statuses!r}")
            for status in statuses:
                _check_status(status, f"{name} entry")
        if not self.unprocessed_statuses <= self.retryable_statuses:
            extra = sorted(self.unprocessed_statuses - self.retryable_statuses)
            raise ValueError(f"unprocessed_statuses not in retryable_statuses: {extra}")


@dataclass(frozen=True)
class RetryRequest:
    """The outcome of a request's latest attempt."""

    request_id: str
    status: int
    idempotent: bool
    attempt: int
    remaining_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError(f"request_id must be a non-empty string, got {self.request_id!r}")
        _check_status(self.status, "status")
        if not isinstance(self.idempotent, bool):
            raise ValueError(f"idempotent must be a bool, got {self.idempotent!r}")
        _check_int(self.attempt, "attempt", 1)
        _check_int(self.remaining_ms, "remaining_ms", 0)


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry a request; ``delay_ms`` is 0 unless ``retry`` is true."""

    request_id: str
    attempt: int
    retry: bool
    delay_ms: int
    reason: str


def backoff_delay_ms(policy: RetryPolicy, attempt: int) -> int:
    """Return the delay before the attempt following ``attempt``."""
    _check_int(attempt, "attempt", 1)
    if policy.multiplier == 1 or policy.base_delay_ms == 0:
        return policy.base_delay_ms
    # Stop growing once the cap is hit so huge attempt numbers stay cheap.
    delay = policy.base_delay_ms
    for _ in range(attempt - 1):
        if delay >= policy.max_delay_ms:
            break
        delay *= policy.multiplier
    return min(delay, policy.max_delay_ms)


def _reason(request: RetryRequest, policy: RetryPolicy, delay_ms: int) -> str:
    if request.status < 400:
        return "not_an_error"
    if request.status not in policy.retryable_statuses:
        return "status_not_retryable"
    if not request.idempotent and request.status not in policy.unprocessed_statuses:
        return "not_idempotent"
    if request.attempt >= policy.max_attempts:
        return "attempts_exhausted"
    if delay_ms >= request.remaining_ms:
        return "deadline_exceeded"
    return "retry"


def evaluate_retry(request: RetryRequest, policy: RetryPolicy) -> RetryDecision:
    """Decide whether ``request`` should be attempted again under ``policy``."""
    delay_ms = backoff_delay_ms(policy, request.attempt)
    reason = _reason(request, policy, delay_ms)
    retry = reason == "retry"
    return RetryDecision(
        request_id=request.request_id,
        attempt=request.attempt,
        retry=retry,
        delay_ms=delay_ms if retry else 0,
        reason=reason,
    )


_FIELDS = ("request_id", "status", "idempotent", "attempt", "remaining_ms")


def _request(record: object) -> RetryRequest:
    if not isinstance(record, Mapping):
        raise ValueError(f"record must be a mapping, got {record!r}")
    missing = [name for name in _FIELDS if name not in record]
    if missing:
        raise ValueError(f"record is missing {', '.join(missing)}: {dict(record)!r}")
    request_id = record["request_id"]
    return RetryRequest(
        request_id=request_id.strip() if isinstance(request_id, str) else request_id,
        status=record["status"],
        idempotent=record["idempotent"],
        attempt=record["attempt"],
        remaining_ms=record["remaining_ms"],
    )


def evaluate_retries(
    records: Iterable[Mapping[str, object]], policy: RetryPolicy
) -> list[RetryDecision]:
    """Return a decision per record, ordered by request id then attempt.

    Raises :class:`ValueError` when a record is not a mapping, lacks a field,
    holds an invalid value, or repeats a ``(request_id, attempt)`` pair.
    """
    requests = [_request(record) for record in records]
    seen: set[tuple[str, int]] = set()
    for request in requests:
        key = (request.request_id, request.attempt)
        if key in seen:
            raise ValueError(f"duplicate record for request {key[0]!r} attempt {key[1]}")
        seen.add(key)
    decisions = [evaluate_retry(request, policy) for request in requests]
    return sorted(decisions, key=lambda d: (d.request_id, d.attempt))
