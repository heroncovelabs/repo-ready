"""Evaluate structured retry policies for failed HTTP requests.

A :class:`RetryPolicy` describes when a failed request may be attempted again:

- ``max_attempts``: total attempts allowed, including the first one (at least 1);
- ``retry_statuses``: unique HTTP status codes (100-599) that are retryable;
- ``retry_non_idempotent``: whether non-idempotent requests may be retried;
- ``base_delay_seconds`` / ``max_delay_seconds``: exponential backoff bounds,
  where the delay before retry ``n`` is ``base * 2 ** (n - 1)`` capped at the maximum.

A :class:`RetryRequest` describes one failed attempt: its status, its 1-based
attempt number, whether the request is idempotent, and the remaining deadline
budget in seconds (``None`` means no deadline).

:func:`evaluate_retry` checks, in this order, the attempt limit, the status code,
the idempotency flag and the deadline budget, and returns a :class:`RetryDecision`
naming the first rule that stops the retry.  Invalid input raises
:class:`RetryPolicyError`, a ``ValueError``.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_RETRY_STATUSES",
    "MAX_STATUS",
    "MIN_STATUS",
    "REASON_ATTEMPTS_EXHAUSTED",
    "REASON_DEADLINE_EXHAUSTED",
    "REASON_NON_IDEMPOTENT",
    "REASON_RETRY",
    "REASON_STATUS_NOT_RETRYABLE",
    "RetryDecision",
    "RetryPolicy",
    "RetryPolicyError",
    "RetryRequest",
    "evaluate_many",
    "evaluate_retry",
]

MIN_STATUS = 100
MAX_STATUS = 599
DEFAULT_RETRY_STATUSES = (408, 425, 429, 500, 502, 503, 504)

REASON_RETRY = "retry"
REASON_ATTEMPTS_EXHAUSTED = "attempts_exhausted"
REASON_STATUS_NOT_RETRYABLE = "status_not_retryable"
REASON_NON_IDEMPOTENT = "non_idempotent"
REASON_DEADLINE_EXHAUSTED = "deadline_exhausted"

# Largest backoff exponent used; 2 ** 60 keeps float arithmetic finite for any
# reasonable base delay, and the delay is capped by ``max_delay_seconds`` anyway.
_MAX_EXPONENT = 60


class RetryPolicyError(ValueError):
    """Raised when a retry policy, request or decision input is malformed."""


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryPolicyError(f"{name} must be an integer, not {type(value).__name__}")
    if value < minimum:
        raise RetryPolicyError(f"{name} must be at least {minimum}, not {value}")
    return value


def _check_status(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryPolicyError(f"{name} must be an integer, not {type(value).__name__}")
    if not MIN_STATUS <= value <= MAX_STATUS:
        raise RetryPolicyError(
            f"{name} must be between {MIN_STATUS} and {MAX_STATUS}, not {value}"
        )
    return value


def _check_seconds(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryPolicyError(f"{name} must be a number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise RetryPolicyError(f"{name} must be a finite number >= 0, not {value!r}")
    return number


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise RetryPolicyError(f"{name} must be a boolean, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class RetryPolicy:
    """A validated retry policy; statuses are stored sorted."""

    max_attempts: int = 3
    retry_statuses: tuple[int, ...] = DEFAULT_RETRY_STATUSES
    retry_non_idempotent: bool = False
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 30.0

    def __post_init__(self) -> None:
        _check_int("max_attempts", self.max_attempts, 1)
        if isinstance(self.retry_statuses, (str, bytes)) or not isinstance(
            self.retry_statuses, Sequence
        ):
            raise RetryPolicyError(
                f"retry_statuses must be a sequence of integers, not {type(self.retry_statuses).__name__}"
            )
        statuses = [_check_status("retry_statuses entry", item) for item in self.retry_statuses]
        if len(set(statuses)) != len(statuses):
            raise RetryPolicyError("retry_statuses entries must be unique")
        object.__setattr__(self, "retry_statuses", tuple(sorted(statuses)))
        _check_bool("retry_non_idempotent", self.retry_non_idempotent)
        base = _check_seconds("base_delay_seconds", self.base_delay_seconds)
        maximum = _check_seconds("max_delay_seconds", self.max_delay_seconds)
        if base > maximum:
            raise RetryPolicyError(
                f"base_delay_seconds ({base!r}) must not exceed max_delay_seconds ({maximum!r})"
            )
        object.__setattr__(self, "base_delay_seconds", base)
        object.__setattr__(self, "max_delay_seconds", maximum)

    def delay_for(self, attempt: int) -> float:
        """Return the backoff delay in seconds before the retry after ``attempt``."""
        _check_int("attempt", attempt, 1)
        exponent = min(attempt - 1, _MAX_EXPONENT)
        return min(self.base_delay_seconds * (2**exponent), self.max_delay_seconds)


@dataclass(frozen=True)
class RetryRequest:
    """One failed attempt to be evaluated."""

    status: int
    attempt: int = 1
    idempotent: bool = True
    remaining_budget_seconds: float | None = None

    def __post_init__(self) -> None:
        _check_status("status", self.status)
        _check_int("attempt", self.attempt, 1)
        _check_bool("idempotent", self.idempotent)
        if self.remaining_budget_seconds is not None:
            object.__setattr__(
                self,
                "remaining_budget_seconds",
                _check_seconds("remaining_budget_seconds", self.remaining_budget_seconds),
            )


@dataclass(frozen=True)
class RetryDecision:
    """The outcome of evaluating one request against a policy.

    ``delay_seconds`` is the backoff to wait before the retry, and is ``0.0``
    whenever ``retry`` is false.
    """

    retry: bool
    reason: str
    delay_seconds: float = 0.0


def evaluate_retry(policy: RetryPolicy, request: RetryRequest) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise RetryPolicyError(f"policy must be a RetryPolicy, not {type(policy).__name__}")
    if not isinstance(request, RetryRequest):
        raise RetryPolicyError(f"request must be a RetryRequest, not {type(request).__name__}")

    if request.attempt >= policy.max_attempts:
        return RetryDecision(False, REASON_ATTEMPTS_EXHAUSTED)
    if request.status not in policy.retry_statuses:
        return RetryDecision(False, REASON_STATUS_NOT_RETRYABLE)
    if not request.idempotent and not policy.retry_non_idempotent:
        return RetryDecision(False, REASON_NON_IDEMPOTENT)
    delay = policy.delay_for(request.attempt)
    if request.remaining_budget_seconds is not None and delay >= request.remaining_budget_seconds:
        return RetryDecision(False, REASON_DEADLINE_EXHAUSTED)
    return RetryDecision(True, REASON_RETRY, delay)


def evaluate_many(
    policy: RetryPolicy, requests: Sequence[RetryRequest]
) -> tuple[RetryDecision, ...]:
    """Evaluate each request in order and return the decisions in the same order."""
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise RetryPolicyError(
            f"requests must be a sequence of RetryRequest, not {type(requests).__name__}"
        )
    return tuple(evaluate_retry(policy, request) for request in requests)
