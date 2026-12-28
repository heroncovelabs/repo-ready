"""Evaluate structured retry policies for failed HTTP requests (variant d28d-095).

Pure standard library.  A :class:`RetryPolicy` describes which HTTP statuses
may be retried, how many attempts are allowed and how the exponential backoff
grows.  :func:`evaluate_retry` applies it to one :class:`RetryRequest`, and
:func:`evaluate_retries` to a batch of mapping records with the keys:

- ``request_id``: non-empty string identifying the request, unique per batch;
- ``status``: HTTP status code of the last response, ``100``-``599``;
- ``idempotent``: whether the request may safely be sent more than once;
- ``attempt``: number of attempts already made, at least ``1``;
- ``remaining_ms``: milliseconds left in the request deadline, at least ``0``.

The checks run in a fixed order and the first one that fails gives the reason:

- ``not_error``: the status is below 400, so there is nothing to retry;
- ``status_not_retryable``: the status is not in ``retryable_statuses``;
- ``not_idempotent``: the request is not idempotent and the status is not in
  ``unsafe_retryable_statuses`` (statuses meaning the server did not act);
- ``attempts_exhausted``: ``attempt`` has reached ``max_attempts``;
- ``deadline_exceeded``: the backoff delay leaves no budget for the retry,
  i.e. it is greater than or equal to ``remaining_ms``;
- ``retry``: the request should be retried after ``delay_ms``.

The backoff before attempt ``n + 1`` is ``base_delay_ms * 2 ** (n - 1)``,
capped at ``max_delay_ms``.  Batch decisions are ordered by ``request_id`` so
the output does not depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_RETRYABLE_STATUSES",
    "DEFAULT_UNSAFE_RETRYABLE_STATUSES",
    "REASONS",
    "RetryDecision",
    "RetryPolicy",
    "RetryRequest",
    "evaluate_retries",
    "evaluate_retry",
]

DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

#: Statuses where the server did not process the request, so even a
#: non-idempotent request may be resent.
DEFAULT_UNSAFE_RETRYABLE_STATUSES = frozenset({425, 429, 503})

REASONS = (
    "not_error",
    "status_not_retryable",
    "not_idempotent",
    "attempts_exhausted",
    "deadline_exceeded",
    "retry",
)

_RECORD_KEYS = frozenset({"request_id", "status", "idempotent", "attempt", "remaining_ms"})


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_status(name: str, value: object) -> int:
    status = _require_int(name, value, 100)
    if status > 599:
        raise ValueError(f"{name} must be <= 599, got {status}")
    return status


def _require_statuses(name: str, values: object) -> frozenset[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a collection of status codes, got {values!r}")
    return frozenset(_require_status(name, value) for value in values)


@dataclass(frozen=True)
class RetryPolicy:
    """Retry limits, backoff and status classification; validated on creation."""

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    retryable_statuses: frozenset[int] = field(default=DEFAULT_RETRYABLE_STATUSES)
    unsafe_retryable_statuses: frozenset[int] = field(default=DEFAULT_UNSAFE_RETRYABLE_STATUSES)

    def __post_init__(self) -> None:
        _require_int("max_attempts", self.max_attempts, 1)
        _require_int("base_delay_ms", self.base_delay_ms, 0)
        _require_int("max_delay_ms", self.max_delay_ms, self.base_delay_ms)
        retryable = _require_statuses("retryable_statuses", self.retryable_statuses)
        unsafe = _require_statuses("unsafe_retryable_statuses", self.unsafe_retryable_statuses)
        if not unsafe <= retryable:
            extra = ", ".join(str(status) for status in sorted(unsafe - retryable))
            raise ValueError(f"unsafe_retryable_statuses must be retryable, got {extra}")
        object.__setattr__(self, "retryable_statuses", retryable)
        object.__setattr__(self, "unsafe_retryable_statuses", unsafe)

    def backoff_ms(self, attempt: int) -> int:
        """Delay before the attempt following ``attempt`` (1-based)."""
        _require_int("attempt", attempt, 1)
        if self.base_delay_ms == 0:
            return 0
        # Compare exponents first so huge attempts never build huge integers.
        if attempt - 1 >= self.max_delay_ms.bit_length():
            return self.max_delay_ms
        return min(self.max_delay_ms, self.base_delay_ms * 2 ** (attempt - 1))


@dataclass(frozen=True)
class RetryRequest:
    """The outcome of the latest attempt of one request; validated on creation."""

    request_id: str
    status: int
    idempotent: bool
    attempt: int
    remaining_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError(f"request_id must be a non-empty string, got {self.request_id!r}")
        object.__setattr__(self, "request_id", self.request_id.strip())
        _require_status("status", self.status)
        if not isinstance(self.idempotent, bool):
            raise ValueError(f"idempotent must be a bool, got {self.idempotent!r}")
        _require_int("attempt", self.attempt, 1)
        _require_int("remaining_ms", self.remaining_ms, 0)


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry a request, after how long, and why."""

    request_id: str
    retry: bool
    delay_ms: int
    reason: str


def evaluate_retry(request: RetryRequest, policy: RetryPolicy) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``."""
    if not isinstance(request, RetryRequest):
        raise TypeError(f"request must be a RetryRequest, got {type(request).__name__}")
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be a RetryPolicy, got {type(policy).__name__}")

    def stop(reason: str) -> RetryDecision:
        return RetryDecision(request.request_id, retry=False, delay_ms=0, reason=reason)

    if request.status < 400:
        return stop("not_error")
    if request.status not in policy.retryable_statuses:
        return stop("status_not_retryable")
    if not request.idempotent and request.status not in policy.unsafe_retryable_statuses:
        return stop("not_idempotent")
    if request.attempt >= policy.max_attempts:
        return stop("attempts_exhausted")
    delay_ms = policy.backoff_ms(request.attempt)
    if delay_ms >= request.remaining_ms:
        return stop("deadline_exceeded")
    return RetryDecision(request.request_id, retry=True, delay_ms=delay_ms, reason="retry")


def _parse_record(index: int, record: object) -> RetryRequest:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
    missing = _RECORD_KEYS - record.keys()
    if missing:
        raise ValueError(f"record {index} is missing {', '.join(sorted(missing))}")
    unknown = record.keys() - _RECORD_KEYS
    if unknown:
        raise ValueError(f"record {index} has unknown keys {', '.join(sorted(map(str, unknown)))}")
    try:
        return RetryRequest(**{key: record[key] for key in _RECORD_KEYS})
    except ValueError as exc:
        raise ValueError(f"record {index}: {exc}") from None


def evaluate_retries(
    records: Iterable[Mapping[str, object]], policy: RetryPolicy
) -> list[RetryDecision]:
    """Evaluate every record under ``policy``, ordered by ``request_id``.

    Raises :class:`ValueError` for malformed records or duplicate request ids.
    """
    requests = [_parse_record(index, record) for index, record in enumerate(records)]
    seen: set[str] = set()
    for request in requests:
        if request.request_id in seen:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        seen.add(request.request_id)
    requests.sort(key=lambda request: request.request_id)
    return [evaluate_retry(request, policy) for request in requests]
