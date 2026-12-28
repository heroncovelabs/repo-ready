"""Decide whether failed HTTP requests may be retried (variant d28d-085).

:func:`evaluate_retry` checks one :class:`AttemptRecord` against a
:class:`RetryPolicy` and returns a :class:`RetryDecision`.  The first rule
that matches gives the reason:

1. ``status_not_retryable``: the status is not in ``retryable_statuses``.
2. ``not_idempotent``: the request is not idempotent and the policy does not
   set ``retry_non_idempotent``.
3. ``attempts_exhausted``: ``attempt`` has reached ``max_attempts``.
4. ``deadline_exceeded``: the delay would use up the whole remaining deadline.
5. ``retry``: retry after ``delay_ms``.

The backoff is ``base_delay_ms * multiplier ** (attempt - 1)``, capped at
``max_delay_ms``.  There is no jitter, so results are deterministic.  A
server-requested ``retry_after_ms`` longer than the backoff replaces it and is
not capped; only the deadline limits it.

All durations are whole milliseconds.  Invalid input raises
:class:`RetryPolicyError`.  Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, fields

__all__ = [
    "DEFAULT_RETRYABLE_STATUSES",
    "MAX_ATTEMPTS_LIMIT",
    "AttemptRecord",
    "RetryDecision",
    "RetryPolicy",
    "RetryPolicyError",
    "evaluate_retries",
    "evaluate_retry",
    "parse_policy",
    "parse_record",
]

DEFAULT_RETRYABLE_STATUSES = (408, 429, 500, 502, 503, 504)
MAX_ATTEMPTS_LIMIT = 100


class RetryPolicyError(ValueError):
    """A policy or attempt record is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """Retry limits.  ``max_attempts`` counts the first try.

    ``retryable_statuses`` holds distinct 4xx/5xx codes and is stored sorted;
    when empty, nothing is retried.
    """

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    multiplier: int = 2
    retryable_statuses: tuple[int, ...] = DEFAULT_RETRYABLE_STATUSES
    retry_non_idempotent: bool = False

    def __post_init__(self) -> None:
        _check_int(self.max_attempts, "max_attempts", 1, MAX_ATTEMPTS_LIMIT)
        _check_int(self.base_delay_ms, "base_delay_ms", 0)
        _check_int(self.max_delay_ms, "max_delay_ms", 0)
        if self.base_delay_ms > self.max_delay_ms:
            raise RetryPolicyError("base_delay_ms must not exceed max_delay_ms")
        _check_int(self.multiplier, "multiplier", 1)
        _check_bool(self.retry_non_idempotent, "retry_non_idempotent")
        statuses = self.retryable_statuses
        if not isinstance(statuses, (list, tuple, set, frozenset)):
            raise RetryPolicyError("retryable_statuses must be a list, tuple or set")
        for status in statuses:
            _check_int(status, "retryable status", 400, 599)
        if len(set(statuses)) != len(statuses):
            raise RetryPolicyError("retryable_statuses must not contain duplicates")
        object.__setattr__(self, "retryable_statuses", tuple(sorted(statuses)))


@dataclass(frozen=True)
class AttemptRecord:
    """One finished attempt.  ``attempt`` is 1 for the first try."""

    request_id: str
    status_code: int
    attempt: int
    idempotent: bool
    remaining_deadline_ms: int
    retry_after_ms: int | None = None

    def __post_init__(self) -> None:
        request_id = self.request_id
        if not isinstance(request_id, str) or not request_id or request_id != request_id.strip():
            raise RetryPolicyError("request_id must be a non-empty string without surrounding whitespace")
        _check_int(self.status_code, "status_code", 100, 599)
        _check_int(self.attempt, "attempt", 1)
        _check_bool(self.idempotent, "idempotent")
        _check_int(self.remaining_deadline_ms, "remaining_deadline_ms", 0)
        if self.retry_after_ms is not None:
            _check_int(self.retry_after_ms, "retry_after_ms", 0)


@dataclass(frozen=True)
class RetryDecision:
    """The outcome for one attempt.  ``delay_ms`` is ``None`` unless retrying."""

    request_id: str
    attempt: int
    retry: bool
    reason: str
    delay_ms: int | None = None


def evaluate_retry(policy: RetryPolicy, record: AttemptRecord) -> RetryDecision:
    """Decide whether ``record`` may be retried under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise RetryPolicyError("policy must be a RetryPolicy")
    if not isinstance(record, AttemptRecord):
        raise RetryPolicyError("record must be an AttemptRecord")

    def stop(reason: str) -> RetryDecision:
        return RetryDecision(record.request_id, record.attempt, False, reason)

    if record.status_code not in policy.retryable_statuses:
        return stop("status_not_retryable")
    if not record.idempotent and not policy.retry_non_idempotent:
        return stop("not_idempotent")
    if record.attempt >= policy.max_attempts:
        return stop("attempts_exhausted")
    # attempt < max_attempts <= MAX_ATTEMPTS_LIMIT bounds the exponent.
    backoff = min(policy.base_delay_ms * policy.multiplier ** (record.attempt - 1), policy.max_delay_ms)
    delay = max(backoff, record.retry_after_ms or 0)
    if delay >= record.remaining_deadline_ms:
        return stop("deadline_exceeded")
    return RetryDecision(record.request_id, record.attempt, True, "retry", delay)


def evaluate_retries(policy: RetryPolicy, records: Iterable[AttemptRecord]) -> tuple[RetryDecision, ...]:
    """Evaluate many records, ordered by ``(request_id, attempt)``.

    Empty input gives an empty tuple.  Two records with the same
    ``request_id`` and ``attempt`` are rejected.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryPolicyError("policy must be a RetryPolicy")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise RetryPolicyError("records must be an iterable of AttemptRecord")
    decisions: dict[tuple[str, int], RetryDecision] = {}
    for record in records:
        decision = evaluate_retry(policy, record)
        key = (decision.request_id, decision.attempt)
        if key in decisions:
            raise RetryPolicyError(f"duplicate record for request {key[0]!r} attempt {key[1]}")
        decisions[key] = decision
    return tuple(decisions[key] for key in sorted(decisions))


def parse_policy(data: Mapping[str, object]) -> RetryPolicy:
    """Build a :class:`RetryPolicy` from a mapping; unknown keys are errors."""
    _check_keys(data, RetryPolicy, "policy")
    return RetryPolicy(**data)


def parse_record(data: Mapping[str, object]) -> AttemptRecord:
    """Build an :class:`AttemptRecord` from a mapping; unknown keys are errors."""
    _check_keys(data, AttemptRecord, "record")
    return AttemptRecord(**data)


def _check_keys(data: object, cls: type, name: str) -> None:
    if not isinstance(data, Mapping):
        raise RetryPolicyError(f"{name} must be a mapping")
    unknown = set(data) - {field.name for field in fields(cls)}
    if unknown:
        raise RetryPolicyError(f"{name} has unknown keys: {', '.join(sorted(map(repr, unknown)))}")
    missing = [field.name for field in fields(cls) if field.default is MISSING and field.name not in data]
    if missing:
        raise RetryPolicyError(f"{name} is missing keys: {', '.join(missing)}")


def _check_int(value: object, name: str, minimum: int, maximum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryPolicyError(f"{name} must be an integer")
    if value < minimum:
        raise RetryPolicyError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise RetryPolicyError(f"{name} must be at most {maximum}")


def _check_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise RetryPolicyError(f"{name} must be a boolean")
