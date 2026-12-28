"""Evaluate retry decisions for failed HTTP requests (variant d28d-015).

Pure standard library.  A :class:`RetryPolicy` describes which HTTP status
codes may be retried, how many attempts are allowed and how the backoff
delay grows.  :func:`evaluate_retry` applies the policy to one
:class:`RetryRequest` and returns a :class:`RetryDecision`; the rules are
checked in this order, and the first that matches gives the reason:

- ``not_an_error``: the status is below 400, so there is nothing to retry;
- ``attempts_exhausted``: ``attempt`` already reached ``max_attempts``;
- ``non_retryable_status``: the status is not in ``retryable_statuses``;
- ``not_idempotent``: the request is not idempotent and the status is not
  in ``safe_non_idempotent_statuses`` (statuses that guarantee the server
  did not process the request, such as 429 and 503);
- ``deadline_exceeded``: the backoff delay does not fit strictly within the
  remaining deadline budget;
- ``retry``: the request should be retried after ``delay_ms``.

The backoff delay before attempt ``n + 1`` is
``min(max_delay_ms, base_delay_ms * multiplier ** (n - 1))``, rounded down
to whole milliseconds.

:func:`evaluate_retries` validates raw mapping records with the keys
``id``, ``status``, ``attempt``, ``idempotent`` and ``deadline_remaining_ms``
and returns decisions ordered by ``id``, so the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "REASONS",
    "RetryDecision",
    "RetryPolicy",
    "RetryRequest",
    "evaluate_retries",
    "evaluate_retry",
]

#: Every reason a decision can carry, in the order the rules are checked.
REASONS = (
    "not_an_error",
    "attempts_exhausted",
    "non_retryable_status",
    "not_idempotent",
    "deadline_exceeded",
    "retry",
)

_MIN_STATUS = 100
_MAX_STATUS = 599
_ERROR_STATUS = 400

_RECORD_KEYS = frozenset(
    {"id", "status", "attempt", "idempotent", "deadline_remaining_ms"}
)


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _require_status(value: object, name: str) -> int:
    status = _require_int(value, name, _MIN_STATUS)
    if status > _MAX_STATUS:
        raise ValueError(f"{name} must be <= {_MAX_STATUS}, got {status!r}")
    return status


def _require_statuses(values: object, name: str) -> frozenset[int]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a collection of status codes")
    return frozenset(_require_status(value, name) for value in values)


@dataclass(frozen=True)
class RetryPolicy:
    """How many attempts are allowed, for which statuses, and the backoff."""

    max_attempts: int = 3
    retryable_statuses: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
    safe_non_idempotent_statuses: frozenset[int] = frozenset({429, 503})
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    multiplier: float = 2.0

    def __post_init__(self) -> None:
        _require_int(self.max_attempts, "max_attempts", 1)
        retryable = _require_statuses(self.retryable_statuses, "retryable_statuses")
        safe = _require_statuses(
            self.safe_non_idempotent_statuses, "safe_non_idempotent_statuses"
        )
        if not safe <= retryable:
            extra = sorted(safe - retryable)
            raise ValueError(
                f"safe_non_idempotent_statuses must be retryable, got {extra!r}"
            )
        object.__setattr__(self, "retryable_statuses", retryable)
        object.__setattr__(self, "safe_non_idempotent_statuses", safe)
        _require_int(self.base_delay_ms, "base_delay_ms", 0)
        _require_int(self.max_delay_ms, "max_delay_ms", 0)
        if self.base_delay_ms > self.max_delay_ms:
            raise ValueError("base_delay_ms must not exceed max_delay_ms")
        if isinstance(self.multiplier, bool) or not isinstance(
            self.multiplier, (int, float)
        ):
            raise ValueError(f"multiplier must be a number, got {self.multiplier!r}")
        if not 1.0 <= self.multiplier < float("inf"):
            raise ValueError(f"multiplier must be finite and >= 1, got {self.multiplier!r}")

    def delay_ms(self, attempt: int) -> int:
        """Backoff before the attempt following ``attempt`` (1-based)."""
        _require_int(attempt, "attempt", 1)
        delay = float(self.base_delay_ms)
        for _ in range(attempt - 1):
            delay *= self.multiplier
            if delay >= self.max_delay_ms:
                return self.max_delay_ms
        return int(delay)


@dataclass(frozen=True)
class RetryRequest:
    """A failed attempt: its status, attempt number and remaining budget."""

    status: int
    attempt: int
    idempotent: bool
    deadline_remaining_ms: int
    id: str = ""

    def __post_init__(self) -> None:
        _require_status(self.status, "status")
        _require_int(self.attempt, "attempt", 1)
        if not isinstance(self.idempotent, bool):
            raise ValueError(f"idempotent must be a bool, got {self.idempotent!r}")
        _require_int(self.deadline_remaining_ms, "deadline_remaining_ms", 0)
        if not isinstance(self.id, str):
            raise ValueError(f"id must be a string, got {self.id!r}")


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry, after how long, and why."""

    retry: bool
    delay_ms: int
    reason: str
    id: str = ""


def evaluate_retry(request: RetryRequest, policy: RetryPolicy) -> RetryDecision:
    """Apply ``policy`` to one failed ``request``."""
    if not isinstance(request, RetryRequest):
        raise TypeError("request must be a RetryRequest")
    if not isinstance(policy, RetryPolicy):
        raise TypeError("policy must be a RetryPolicy")

    def stop(reason: str) -> RetryDecision:
        return RetryDecision(retry=False, delay_ms=0, reason=reason, id=request.id)

    if request.status < _ERROR_STATUS:
        return stop("not_an_error")
    if request.attempt >= policy.max_attempts:
        return stop("attempts_exhausted")
    if request.status not in policy.retryable_statuses:
        return stop("non_retryable_status")
    if (
        not request.idempotent
        and request.status not in policy.safe_non_idempotent_statuses
    ):
        return stop("not_idempotent")
    delay = policy.delay_ms(request.attempt)
    if delay >= request.deadline_remaining_ms:
        return stop("deadline_exceeded")
    return RetryDecision(retry=True, delay_ms=delay, reason="retry", id=request.id)


def _parse_record(index: int, record: object) -> RetryRequest:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {record!r}")
    missing = sorted(_RECORD_KEYS - record.keys())
    if missing:
        raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in record.keys() - _RECORD_KEYS)
    if unknown:
        raise ValueError(f"record {index} has unknown keys: {', '.join(unknown)}")
    record_id = record["id"]
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(f"record {index} id must be a non-empty string")
    try:
        return RetryRequest(
            status=record["status"],
            attempt=record["attempt"],
            idempotent=record["idempotent"],
            deadline_remaining_ms=record["deadline_remaining_ms"],
            id=record_id.strip(),
        )
    except ValueError as error:
        raise ValueError(f"record {index} ({record_id.strip()!r}): {error}") from None


def evaluate_retries(
    records: Iterable[Mapping[str, object]], policy: RetryPolicy
) -> list[RetryDecision]:
    """Validate ``records`` and return one decision per record, ordered by id."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("records must be an iterable of mappings")
    requests = [_parse_record(index, record) for index, record in enumerate(records)]
    seen: set[str] = set()
    for request in requests:
        if request.id in seen:
            raise ValueError(f"duplicate record id: {request.id!r}")
        seen.add(request.id)
    requests.sort(key=lambda request: request.id)
    return [evaluate_retry(request, policy) for request in requests]
