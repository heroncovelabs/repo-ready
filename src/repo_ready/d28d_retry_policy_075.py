"""Evaluate retry decisions for failed HTTP requests (variant d28d-075).

Pure standard library.  A :class:`RetryPolicy` describes which HTTP status
codes may be retried, how many attempts are allowed and how the exponential
backoff grows.  :func:`evaluate_retry` applies a policy to one
:class:`RetryAttempt` and returns a :class:`RetryDecision`; the checks run in
this order and the first failing one names the reason:

- ``not_retryable_status``: the status is not in the policy's retryable set;
- ``not_idempotent``: the request is not idempotent and the status does not
  guarantee the server left it unprocessed;
- ``attempts_exhausted``: the attempt that failed was the last one allowed;
- ``deadline_exceeded``: the backoff delay does not fit the remaining budget;
- ``retry``: the request should be retried after ``delay_ms``.

The backoff delay is ``base_delay_ms * multiplier ** (attempt - 1)`` capped at
``max_delay_ms``, raised to any server ``Retry-After`` hint.  No jitter is
applied, so decisions are deterministic.

:func:`evaluate_retry_records` takes mappings with the keys ``id``,
``status``, ``idempotent``, ``attempt``, ``remaining_ms`` and optionally
``retry_after_ms``, validates them strictly and returns decisions ordered by
request id regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_RETRYABLE_STATUSES",
    "DEFAULT_UNPROCESSED_STATUSES",
    "REASONS",
    "RetryAttempt",
    "RetryDecision",
    "RetryPolicy",
    "evaluate_retry",
    "evaluate_retry_records",
]

#: Transient failures worth retrying for idempotent requests.
DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

#: Statuses meaning the server did not process the request, so even
#: non-idempotent requests are safe to retry.
DEFAULT_UNPROCESSED_STATUSES = frozenset({425, 429, 503})

#: Every reason a decision can carry.
REASONS = (
    "not_retryable_status",
    "not_idempotent",
    "attempts_exhausted",
    "deadline_exceeded",
    "retry",
)

_MIN_STATUS = 100
_MAX_STATUS = 599


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    return value


def _require_status(value: object, field: str) -> int:
    status = _require_int(value, field, _MIN_STATUS)
    if status > _MAX_STATUS:
        raise ValueError(f"{field} must be <= {_MAX_STATUS}, got {status}")
    return status


@dataclass(frozen=True)
class RetryPolicy:
    """Retry limits and backoff settings; delays are in milliseconds."""

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    multiplier: int = 2
    retryable_statuses: frozenset[int] = DEFAULT_RETRYABLE_STATUSES
    unprocessed_statuses: frozenset[int] = DEFAULT_UNPROCESSED_STATUSES

    def __post_init__(self) -> None:
        _require_int(self.max_attempts, "max_attempts", 1)
        _require_int(self.base_delay_ms, "base_delay_ms", 0)
        _require_int(self.max_delay_ms, "max_delay_ms", self.base_delay_ms)
        _require_int(self.multiplier, "multiplier", 1)
        for field in ("retryable_statuses", "unprocessed_statuses"):
            statuses = getattr(self, field)
            if not isinstance(statuses, frozenset):
                raise ValueError(f"{field} must be a frozenset, got {statuses!r}")
            for status in statuses:
                _require_status(status, field)
        if not self.unprocessed_statuses <= self.retryable_statuses:
            raise ValueError("unprocessed_statuses must be a subset of retryable_statuses")

    def backoff_ms(self, attempt: int) -> int:
        """Return the capped delay before retrying after failed ``attempt``."""
        _require_int(attempt, "attempt", 1)
        # Stop multiplying once the cap is reached so huge attempts stay cheap.
        delay = self.base_delay_ms
        for _ in range(attempt - 1):
            if delay >= self.max_delay_ms:
                break
            delay *= self.multiplier
        return min(delay, self.max_delay_ms)


@dataclass(frozen=True)
class RetryAttempt:
    """One failed request: its 1-based ``attempt`` number and time left."""

    request_id: str
    status: int
    idempotent: bool
    attempt: int
    remaining_ms: int
    retry_after_ms: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError(f"request_id must be a non-empty string, got {self.request_id!r}")
        _require_status(self.status, "status")
        if not isinstance(self.idempotent, bool):
            raise ValueError(f"idempotent must be a bool, got {self.idempotent!r}")
        _require_int(self.attempt, "attempt", 1)
        _require_int(self.remaining_ms, "remaining_ms", 0)
        if self.retry_after_ms is not None:
            _require_int(self.retry_after_ms, "retry_after_ms", 0)


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry ``request_id``, after how long, and why."""

    request_id: str
    retry: bool
    delay_ms: int
    reason: str


def evaluate_retry(attempt: RetryAttempt, policy: RetryPolicy | None = None) -> RetryDecision:
    """Decide whether the failed ``attempt`` should be retried under ``policy``."""
    if not isinstance(attempt, RetryAttempt):
        raise TypeError(f"attempt must be a RetryAttempt, got {type(attempt).__name__}")
    if policy is None:
        policy = RetryPolicy()
    elif not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be a RetryPolicy, got {type(policy).__name__}")

    def stop(reason: str) -> RetryDecision:
        return RetryDecision(attempt.request_id, retry=False, delay_ms=0, reason=reason)

    if attempt.status not in policy.retryable_statuses:
        return stop("not_retryable_status")
    if not attempt.idempotent and attempt.status not in policy.unprocessed_statuses:
        return stop("not_idempotent")
    if attempt.attempt >= policy.max_attempts:
        return stop("attempts_exhausted")
    delay = max(policy.backoff_ms(attempt.attempt), attempt.retry_after_ms or 0)
    if delay > attempt.remaining_ms:
        return stop("deadline_exceeded")
    return RetryDecision(attempt.request_id, retry=True, delay_ms=delay, reason="retry")


_REQUIRED_KEYS = ("id", "status", "idempotent", "attempt", "remaining_ms")


def _parse_record(record: object, index: int) -> RetryAttempt:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
    missing = [key for key in _REQUIRED_KEYS if key not in record]
    if missing:
        raise ValueError(f"record {index} is missing {', '.join(missing)}")
    try:
        return RetryAttempt(
            request_id=record["id"],
            status=record["status"],
            idempotent=record["idempotent"],
            attempt=record["attempt"],
            remaining_ms=record["remaining_ms"],
            retry_after_ms=record.get("retry_after_ms"),
        )
    except ValueError as exc:
        raise ValueError(f"record {index}: {exc}") from None


def evaluate_retry_records(
    records: Iterable[Mapping[str, object]],
    policy: RetryPolicy | None = None,
) -> list[RetryDecision]:
    """Evaluate every record and return the decisions sorted by request id.

    Raises :class:`ValueError` for malformed records or duplicate ids.
    """
    attempts = [_parse_record(record, index) for index, record in enumerate(records)]
    seen: set[str] = set()
    for item in attempts:
        if item.request_id in seen:
            raise ValueError(f"duplicate request id {item.request_id!r}")
        seen.add(item.request_id)
    attempts.sort(key=lambda item: item.request_id)
    return [evaluate_retry(item, policy) for item in attempts]
