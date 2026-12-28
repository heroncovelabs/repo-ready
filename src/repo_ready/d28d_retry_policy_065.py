"""Structured HTTP retry policy evaluation (variant d28d-065).

A :class:`RetryPolicy` names which HTTP status codes are retryable, how many
attempts are allowed, whether non-idempotent requests may be retried, and the
minimum remaining deadline budget (in seconds) needed to attempt another try.
:func:`evaluate_retry` combines a policy with one failed attempt and returns a
:class:`RetryDecision` with the decision, a stable reason code and the
exponential backoff delay to wait before the next attempt.

Validation raises :class:`RetryPolicyError` (a ``ValueError``) for malformed
input. Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "DEFAULT_RETRYABLE_STATUSES",
    "MAX_ATTEMPTS_LIMIT",
    "RetryDecision",
    "RetryPolicy",
    "RetryPolicyError",
    "evaluate_retry",
]

DEFAULT_RETRYABLE_STATUSES: tuple[int, ...] = (429, 500, 502, 503, 504)
MAX_ATTEMPTS_LIMIT = 100
_STATUS_MIN = 100
_STATUS_MAX = 599


class RetryPolicyError(ValueError):
    """Raised when a retry policy or an evaluation input is invalid."""


@dataclass(frozen=True)
class RetryPolicy:
    """A validated, normalized retry policy.

    - ``retryable_statuses``: sorted unique HTTP status codes (100-599) that may be retried;
    - ``max_attempts``: total attempts allowed, including the first (1-100);
    - ``retry_non_idempotent``: whether non-idempotent requests may be retried;
    - ``min_budget_s``: remaining deadline budget (seconds, >= 0) required to retry;
    - ``base_backoff_s``: first backoff delay in seconds (>= 0); doubles per attempt.
    """

    retryable_statuses: tuple[int, ...] = DEFAULT_RETRYABLE_STATUSES
    max_attempts: int = 3
    retry_non_idempotent: bool = False
    min_budget_s: float = 0.0
    base_backoff_s: float = 0.5

    def __post_init__(self) -> None:
        statuses = _validate_statuses(self.retryable_statuses)
        object.__setattr__(self, "retryable_statuses", statuses)
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise RetryPolicyError("max_attempts must be an integer")
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS_LIMIT:
            raise RetryPolicyError(
                f"max_attempts must be between 1 and {MAX_ATTEMPTS_LIMIT}, not {self.max_attempts}"
            )
        if not isinstance(self.retry_non_idempotent, bool):
            raise RetryPolicyError("retry_non_idempotent must be a boolean")
        _check_non_negative_float("min_budget_s", self.min_budget_s)
        _check_non_negative_float("base_backoff_s", self.base_backoff_s)


@dataclass(frozen=True)
class RetryDecision:
    """The outcome of evaluating one failed attempt.

    ``reason`` is one of: ``"retry"``, ``"status_not_retryable"``,
    ``"non_idempotent"``, ``"attempts_exhausted"``, ``"budget_exhausted"``.
    ``delay_s`` is the backoff to wait before retrying (0.0 when not retrying).
    """

    retry: bool
    reason: str
    delay_s: float


def evaluate_retry(
    policy: RetryPolicy,
    *,
    status: int,
    idempotent: bool,
    remaining_budget_s: float,
    attempt: int,
) -> RetryDecision:
    """Decide whether to retry after failed ``attempt`` (1-based) with HTTP ``status``.

    Checks run in order: status retryable, idempotency, attempts left, and
    deadline budget. The backoff for attempt ``n`` is
    ``base_backoff_s * 2 ** (n - 1)``.
    """
    if not isinstance(policy, RetryPolicy):
        raise RetryPolicyError("policy must be a RetryPolicy")
    _check_status(status)
    if not isinstance(idempotent, bool):
        raise RetryPolicyError("idempotent must be a boolean")
    _check_non_negative_float("remaining_budget_s", remaining_budget_s)
    if isinstance(attempt, bool) or not isinstance(attempt, int):
        raise RetryPolicyError("attempt must be an integer")
    if attempt < 1:
        raise RetryPolicyError(f"attempt must be at least 1, not {attempt}")

    if status not in policy.retryable_statuses:
        return RetryDecision(False, "status_not_retryable", 0.0)
    if not idempotent and not policy.retry_non_idempotent:
        return RetryDecision(False, "non_idempotent", 0.0)
    if attempt >= policy.max_attempts:
        return RetryDecision(False, "attempts_exhausted", 0.0)
    delay = policy.base_backoff_s * (2 ** (attempt - 1))
    if remaining_budget_s < policy.min_budget_s + delay:
        return RetryDecision(False, "budget_exhausted", 0.0)
    return RetryDecision(True, "retry", delay)


def _validate_statuses(value: object) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise RetryPolicyError("retryable_statuses must be a sequence of integers")
    for status in value:
        _check_status(status)
    return tuple(sorted(set(value)))


def _check_status(status: object) -> None:
    if isinstance(status, bool) or not isinstance(status, int):
        raise RetryPolicyError("status must be an integer")
    if not _STATUS_MIN <= status <= _STATUS_MAX:
        raise RetryPolicyError(
            f"status must be between {_STATUS_MIN} and {_STATUS_MAX}, not {status}"
        )


def _check_non_negative_float(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryPolicyError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise RetryPolicyError(f"{name} must be a finite number >= 0, not {value!r}")
