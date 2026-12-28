"""Evaluate structured retry policies for failed HTTP requests (variant d28d-115).

Pure standard library.  A :class:`RetryPolicy` describes which HTTP status
codes may be retried, how many attempts are allowed and how the exponential
backoff delay grows.  :func:`evaluate_retry` applies a policy to one
:class:`RetryAttempt` and returns a :class:`RetryDecision`; the checks run in
this order and the first failing one names the decision's ``reason``:

- ``non_retryable_status``: the status is not in ``retryable_statuses``;
- ``not_idempotent``: the request is not idempotent and its status is not in
  ``non_idempotent_statuses`` (statuses meaning the server did not process it);
- ``attempts_exhausted``: ``attempt`` already reached ``max_attempts``;
- ``deadline_exceeded``: the backoff delay does not fit strictly inside the
  remaining deadline budget, leaving no time for the retried request;
- ``retry``: the request should be retried after ``delay_ms``.

The backoff delay for attempt ``n`` (1-based, the attempt that just failed) is
``base_delay_ms * 2 ** (n - 1)``, capped at ``max_delay_ms``.

:func:`evaluate_records` validates raw mappings with exactly the keys
``id``, ``status``, ``idempotent``, ``attempt`` and ``remaining_ms`` and
returns decisions ordered by request id, then attempt, so the output does not
depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_NON_IDEMPOTENT_STATUSES",
    "DEFAULT_RETRYABLE_STATUSES",
    "REASONS",
    "RetryAttempt",
    "RetryDecision",
    "RetryPolicy",
    "backoff_delay_ms",
    "evaluate_records",
    "evaluate_retry",
]

DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
DEFAULT_NON_IDEMPOTENT_STATUSES = frozenset({425, 429})

#: Every decision reason, in the order the checks run.
REASONS = (
    "non_retryable_status",
    "not_idempotent",
    "attempts_exhausted",
    "deadline_exceeded",
    "retry",
)

_MIN_STATUS = 100
_MAX_STATUS = 599
_RECORD_KEYS = frozenset({"id", "status", "idempotent", "attempt", "remaining_ms"})


def _require_int(name: str, value: object, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum or (maximum is not None and value > maximum):
        upper = "" if maximum is None else f" and <= {maximum}"
        raise ValueError(f"{name} must be >= {minimum}{upper}, got {value}")
    return value


def _require_statuses(name: str, value: object) -> frozenset[int]:
    if not isinstance(value, frozenset):
        raise TypeError(f"{name} must be a frozenset, got {type(value).__name__}")
    for status in value:
        _require_int(f"{name} entry", status, _MIN_STATUS, _MAX_STATUS)
    return value


@dataclass(frozen=True)
class RetryPolicy:
    """Limits and status classes that decide whether a request is retried."""

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    retryable_statuses: frozenset[int] = DEFAULT_RETRYABLE_STATUSES
    non_idempotent_statuses: frozenset[int] = DEFAULT_NON_IDEMPOTENT_STATUSES

    def __post_init__(self) -> None:
        _require_int("max_attempts", self.max_attempts, 1)
        _require_int("base_delay_ms", self.base_delay_ms, 0)
        _require_int("max_delay_ms", self.max_delay_ms, self.base_delay_ms)
        _require_statuses("retryable_statuses", self.retryable_statuses)
        _require_statuses("non_idempotent_statuses", self.non_idempotent_statuses)
        extra = self.non_idempotent_statuses - self.retryable_statuses
        if extra:
            raise ValueError(
                "non_idempotent_statuses must be a subset of retryable_statuses, "
                f"extra: {sorted(extra)}"
            )


@dataclass(frozen=True)
class RetryAttempt:
    """One failed attempt: its status, idempotency, number and deadline budget."""

    status: int
    idempotent: bool
    attempt: int
    remaining_ms: int
    request_id: str = ""

    def __post_init__(self) -> None:
        _require_int("status", self.status, _MIN_STATUS, _MAX_STATUS)
        if not isinstance(self.idempotent, bool):
            raise TypeError(f"idempotent must be a bool, got {type(self.idempotent).__name__}")
        _require_int("attempt", self.attempt, 1)
        _require_int("remaining_ms", self.remaining_ms, 0)
        if not isinstance(self.request_id, str):
            raise TypeError(f"request_id must be a str, got {type(self.request_id).__name__}")


@dataclass(frozen=True)
class RetryDecision:
    """Outcome for one attempt; ``delay_ms`` is 0 unless ``retry`` is true."""

    request_id: str
    attempt: int
    retry: bool
    delay_ms: int
    reason: str


def backoff_delay_ms(policy: RetryPolicy, attempt: int) -> int:
    """Return the capped exponential delay to wait after failed ``attempt``."""
    _require_int("attempt", attempt, 1)
    if policy.base_delay_ms == 0:
        return 0
    # Stop doubling once the cap is reached so huge attempts stay cheap.
    delay = policy.base_delay_ms
    for _ in range(attempt - 1):
        if delay >= policy.max_delay_ms:
            break
        delay *= 2
    return min(delay, policy.max_delay_ms)


def evaluate_retry(policy: RetryPolicy, attempt: RetryAttempt) -> RetryDecision:
    """Decide whether ``attempt`` should be retried under ``policy``."""
    reason = "retry"
    delay = 0
    if attempt.status not in policy.retryable_statuses:
        reason = "non_retryable_status"
    elif not attempt.idempotent and attempt.status not in policy.non_idempotent_statuses:
        reason = "not_idempotent"
    elif attempt.attempt >= policy.max_attempts:
        reason = "attempts_exhausted"
    else:
        delay = backoff_delay_ms(policy, attempt.attempt)
        if delay >= attempt.remaining_ms:
            reason = "deadline_exceeded"
            delay = 0
    return RetryDecision(
        request_id=attempt.request_id,
        attempt=attempt.attempt,
        retry=reason == "retry",
        delay_ms=delay,
        reason=reason,
    )


def _parse_record(record: object) -> RetryAttempt:
    if not isinstance(record, Mapping):
        raise TypeError(f"must be a mapping, got {type(record).__name__}")
    missing = _RECORD_KEYS - record.keys()
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")
    unknown = set(record.keys()) - _RECORD_KEYS
    if unknown:
        raise ValueError(f"unknown keys: {sorted(map(str, unknown))}")
    request_id = record["id"]
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("id must be a non-empty str")
    return RetryAttempt(
        status=record["status"],
        idempotent=record["idempotent"],
        attempt=record["attempt"],
        remaining_ms=record["remaining_ms"],
        request_id=request_id,
    )


def evaluate_records(
    policy: RetryPolicy, records: Iterable[Mapping[str, object]]
) -> list[RetryDecision]:
    """Validate raw ``records`` and return decisions sorted by id, then attempt.

    Raises :class:`ValueError` naming the record index for malformed records
    and for duplicate ``(id, attempt)`` pairs.
    """
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    attempts: dict[tuple[str, int], RetryAttempt] = {}
    for index, record in enumerate(records):
        try:
            parsed = _parse_record(record)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"record {index}: {exc}") from exc
        key = (parsed.request_id, parsed.attempt)
        if key in attempts:
            raise ValueError(
                f"record {index}: duplicate attempt {parsed.attempt} for id {parsed.request_id!r}"
            )
        attempts[key] = parsed
    return [evaluate_retry(policy, attempts[key]) for key in sorted(attempts)]
