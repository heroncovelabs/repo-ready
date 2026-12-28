"""Evaluate structured retry policies for failed HTTP requests (variant d28d-155).

Pure standard library.  A :class:`RetryPolicy` describes which HTTP status
codes are retryable, how many attempts are allowed and how the backoff delay
grows.  :func:`evaluate_retry` applies it to one :class:`RetryRequest`, and
:func:`evaluate_retries` applies it to a batch of mapping records with:

- ``request_id``: a non-empty identifier, required and unique;
- ``status``: the HTTP status code of the last attempt, required;
- ``idempotent``: whether the request is safe to repeat, required;
- ``attempt``: how many attempts were already made (``>= 1``), required;
- ``remaining_ms``: the deadline budget left in milliseconds, required.

Checks run in a fixed order and the first failing one names the reason:

- ``not_retryable``: the status is not in the policy's retryable set;
- ``attempts_exhausted``: ``attempt`` already reached ``max_attempts``;
- ``not_idempotent``: the request is not idempotent and the status does not
  guarantee the server left it unprocessed;
- ``deadline_exceeded``: the backoff delay does not fit strictly inside the
  remaining budget, leaving no time for another attempt;
- ``retry``: all checks passed.

The delay before attempt ``n + 1`` is ``base_delay_ms * 2 ** (n - 1)``, capped
at ``max_delay_ms``.  There is no jitter, so decisions are deterministic, and
batch results are ordered by ``request_id``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_RETRYABLE_STATUSES",
    "DEFAULT_UNPROCESSED_STATUSES",
    "REASONS",
    "RetryDecision",
    "RetryPolicy",
    "RetryRequest",
    "evaluate_retries",
    "evaluate_retry",
]

DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

#: Statuses where the server did not process the request, so retrying is safe
#: even for non-idempotent requests.
DEFAULT_UNPROCESSED_STATUSES = frozenset({425, 429})

REASONS = (
    "retry",
    "not_retryable",
    "attempts_exhausted",
    "not_idempotent",
    "deadline_exceeded",
)

_MIN_STATUS = 100
_MAX_STATUS = 599
_REQUIRED_FIELDS = ("request_id", "status", "idempotent", "attempt", "remaining_ms")


def _require_int(value: object, field: str, minimum: int) -> int:
    # bool is a subclass of int but never a meaningful count or status.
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


def _require_statuses(values: object, field: str) -> frozenset[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{field} must be a collection of status codes, got {values!r}")
    return frozenset(_require_status(value, field) for value in values)


@dataclass(frozen=True)
class RetryPolicy:
    """Retry limits and backoff settings; validated on construction."""

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    retryable_statuses: frozenset[int] = DEFAULT_RETRYABLE_STATUSES
    unprocessed_statuses: frozenset[int] = DEFAULT_UNPROCESSED_STATUSES

    def __post_init__(self) -> None:
        _require_int(self.max_attempts, "max_attempts", 1)
        _require_int(self.base_delay_ms, "base_delay_ms", 0)
        _require_int(self.max_delay_ms, "max_delay_ms", self.base_delay_ms)
        retryable = _require_statuses(self.retryable_statuses, "retryable_statuses")
        unprocessed = _require_statuses(self.unprocessed_statuses, "unprocessed_statuses")
        if not unprocessed <= retryable:
            extra = sorted(unprocessed - retryable)
            raise ValueError(f"unprocessed_statuses must be retryable, got {extra}")
        object.__setattr__(self, "retryable_statuses", retryable)
        object.__setattr__(self, "unprocessed_statuses", unprocessed)

    def delay_ms(self, attempt: int) -> int:
        """Return the backoff delay before the attempt after ``attempt``."""
        _require_int(attempt, "attempt", 1)
        # Cap the exponent so huge attempt counts do not build huge integers.
        exponent = min(attempt - 1, self.max_delay_ms.bit_length() + 1)
        return min(self.max_delay_ms, self.base_delay_ms * 2**exponent)


@dataclass(frozen=True)
class RetryRequest:
    """The outcome of the latest attempt of one request."""

    request_id: str
    status: int
    idempotent: bool
    attempt: int
    remaining_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError(f"request_id must be a non-empty string, got {self.request_id!r}")
        object.__setattr__(self, "request_id", self.request_id.strip())
        _require_status(self.status, "status")
        if not isinstance(self.idempotent, bool):
            raise ValueError(f"idempotent must be a bool, got {self.idempotent!r}")
        _require_int(self.attempt, "attempt", 1)
        _require_int(self.remaining_ms, "remaining_ms", 0)


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry a request, after how long, and why."""

    request_id: str
    retry: bool
    delay_ms: int
    reason: str


def evaluate_retry(request: RetryRequest, policy: RetryPolicy) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``.

    ``delay_ms`` is the backoff to wait before retrying, and ``0`` when the
    decision is not to retry.
    """
    if not isinstance(request, RetryRequest):
        raise TypeError(f"request must be a RetryRequest, got {type(request).__name__}")
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be a RetryPolicy, got {type(policy).__name__}")

    delay = policy.delay_ms(request.attempt)
    if request.status not in policy.retryable_statuses:
        reason = "not_retryable"
    elif request.attempt >= policy.max_attempts:
        reason = "attempts_exhausted"
    elif not request.idempotent and request.status not in policy.unprocessed_statuses:
        reason = "not_idempotent"
    elif delay >= request.remaining_ms:
        reason = "deadline_exceeded"
    else:
        return RetryDecision(request.request_id, True, delay, "retry")
    return RetryDecision(request.request_id, False, 0, reason)


def _parse_record(record: object, index: int) -> RetryRequest:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
    missing = [field for field in _REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"record {index} is missing fields: {', '.join(missing)}")
    try:
        return RetryRequest(**{field: record[field] for field in _REQUIRED_FIELDS})
    except ValueError as exc:
        raise ValueError(f"record {index}: {exc}") from exc


def evaluate_retries(
    records: Iterable[Mapping[str, object]], policy: RetryPolicy
) -> list[RetryDecision]:
    """Evaluate every record under ``policy``, ordered by ``request_id``.

    Raises :class:`ValueError` for malformed records or duplicate request ids;
    extra keys in a record are ignored.
    """
    requests = [_parse_record(record, index) for index, record in enumerate(records)]
    seen: set[str] = set()
    for request in requests:
        if request.request_id in seen:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        seen.add(request.request_id)
    requests.sort(key=lambda request: request.request_id)
    return [evaluate_retry(request, policy) for request in requests]
