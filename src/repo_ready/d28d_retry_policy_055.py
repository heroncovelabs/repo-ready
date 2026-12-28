"""Structured retry policy evaluation (variant d28d-055).

A :class:`RetryPolicy` decides whether a failed HTTP request should be retried
given its response status code, whether the request is idempotent, and how
much of the caller's deadline budget (in milliseconds) remains.

Rules, applied in order:

1. The attempt number must be at least 1 and must be below ``max_attempts``.
2. The remaining budget must be a non-negative number of milliseconds.
3. Non-idempotent requests are retried only when the status is listed in
   ``retry_on_non_idempotent``.
4. The status must be in ``retry_statuses``.
5. The backoff delay ``base_delay_ms * 2 ** (attempt - 1)``, capped at
   ``max_delay_ms``, must fit inside the remaining budget.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "RetryDecision",
    "RetryPolicy",
    "RetryReason",
    "backoff_delay_ms",
    "evaluate_retry",
]

_MIN_STATUS = 100
_MAX_STATUS = 599

DEFAULT_RETRY_STATUSES = (429, 500, 502, 503, 504)


class RetryReason(Enum):
    """Why a retry was or was not allowed."""

    RETRY = "retry"
    MAX_ATTEMPTS_REACHED = "max_attempts_reached"
    STATUS_NOT_RETRYABLE = "status_not_retryable"
    NON_IDEMPOTENT = "non_idempotent"
    DEADLINE_EXCEEDED = "deadline_exceeded"


@dataclass(frozen=True)
class RetryPolicy:
    """A validated retry policy.

    ``retry_statuses`` and ``retry_on_non_idempotent`` are stored as sorted
    tuples of unique integers so equal policies compare equal.
    """

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 5000
    retry_statuses: tuple[int, ...] = field(default=DEFAULT_RETRY_STATUSES)
    retry_on_non_idempotent: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not _is_int(self.max_attempts) or self.max_attempts < 1:
            raise ValueError("max_attempts must be an integer >= 1")
        if not _is_int(self.base_delay_ms) or self.base_delay_ms < 0:
            raise ValueError("base_delay_ms must be an integer >= 0")
        if not _is_int(self.max_delay_ms) or self.max_delay_ms < 0:
            raise ValueError("max_delay_ms must be an integer >= 0")
        if self.max_delay_ms < self.base_delay_ms:
            raise ValueError("max_delay_ms must be >= base_delay_ms")
        object.__setattr__(
            self, "retry_statuses", _normalize_statuses("retry_statuses", self.retry_statuses)
        )
        object.__setattr__(
            self,
            "retry_on_non_idempotent",
            _normalize_statuses("retry_on_non_idempotent", self.retry_on_non_idempotent),
        )
        if not set(self.retry_on_non_idempotent) <= set(self.retry_statuses):
            raise ValueError("retry_on_non_idempotent must be a subset of retry_statuses")


@dataclass(frozen=True)
class RetryDecision:
    """The outcome of :func:`evaluate_retry`."""

    retry: bool
    reason: RetryReason
    delay_ms: int


def backoff_delay_ms(policy: RetryPolicy, attempt: int) -> int:
    """Return the exponential backoff delay before retrying after ``attempt``.

    ``attempt`` is 1-based. The delay is ``base_delay_ms * 2 ** (attempt - 1)``
    capped at ``max_delay_ms``.
    """
    _check_attempt(attempt)
    if policy.base_delay_ms == 0:
        return 0
    # Cap the exponent so huge attempt numbers do not build huge integers.
    exponent = min(attempt - 1, 64)
    return min(policy.max_delay_ms, policy.base_delay_ms * (2**exponent))


def evaluate_retry(
    policy: RetryPolicy,
    *,
    status: int,
    idempotent: bool,
    attempt: int,
    remaining_budget_ms: int | float,
) -> RetryDecision:
    """Decide whether to retry a request that failed with ``status``.

    Raises ``ValueError`` for a malformed status, attempt, budget, or a
    non-boolean ``idempotent`` flag.
    """
    if not isinstance(policy, RetryPolicy):
        raise ValueError("policy must be a RetryPolicy")
    _check_status(status)
    if not isinstance(idempotent, bool):
        raise ValueError("idempotent must be a bool")
    _check_attempt(attempt)
    budget = _check_budget(remaining_budget_ms)

    if attempt >= policy.max_attempts:
        return RetryDecision(False, RetryReason.MAX_ATTEMPTS_REACHED, 0)
    if status not in policy.retry_statuses:
        return RetryDecision(False, RetryReason.STATUS_NOT_RETRYABLE, 0)
    if not idempotent and status not in policy.retry_on_non_idempotent:
        return RetryDecision(False, RetryReason.NON_IDEMPOTENT, 0)

    delay = backoff_delay_ms(policy, attempt)
    if delay > budget:
        return RetryDecision(False, RetryReason.DEADLINE_EXCEEDED, delay)
    return RetryDecision(True, RetryReason.RETRY, delay)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_status(status: object) -> None:
    if not _is_int(status) or not _MIN_STATUS <= status <= _MAX_STATUS:
        raise ValueError(f"status must be an integer from {_MIN_STATUS} to {_MAX_STATUS}")


def _check_attempt(attempt: object) -> None:
    if not _is_int(attempt) or attempt < 1:
        raise ValueError("attempt must be an integer >= 1")


def _check_budget(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("remaining_budget_ms must be a number")
    if math.isnan(value) or value < 0:
        raise ValueError("remaining_budget_ms must be a non-negative number")
    return value


def _normalize_statuses(name: str, values: Iterable[object]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a collection of status codes")
    items = list(values)
    for item in items:
        _check_status(item)
    if len(set(items)) != len(items):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(sorted(items))
