"""Structured retry policy evaluation (variant d28d-145).

A ``RetryPolicy`` holds ``RetryRule`` objects keyed on inclusive HTTP status
code ranges, a maximum attempt count and a minimum remaining deadline budget.
``evaluate_retry`` decides, for one ``RetryRequest`` describing a failed
attempt, whether another attempt is allowed and why.

Rules are sorted by ``(status_min, status_max, action)`` when the policy is
built, and overlapping status ranges are rejected, so the first matching rule
is unambiguous and the outcome never depends on the order rules were given.

Decision order:

1. ``max_attempts_exhausted`` when ``attempt >= max_attempts``;
2. ``no_matching_rule`` when no rule covers the status code;
3. ``rule_forbids_retry`` for ``never`` rules;
4. ``non_idempotent_request`` for ``retry_if_idempotent`` rules on a
   request that is not idempotent;
5. ``deadline_budget_exhausted`` when the remaining budget is below
   ``min_budget_seconds``;
6. ``retry_allowed`` otherwise.

Only the standard library is used. Invalid arguments raise ``TypeError`` for
wrong types and ``ValueError`` for wrong values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

RETRY = "retry"
RETRY_IF_IDEMPOTENT = "retry_if_idempotent"
NEVER = "never"
ACTIONS: frozenset[str] = frozenset({RETRY, RETRY_IF_IDEMPOTENT, NEVER})

MIN_STATUS = 100
MAX_STATUS = 599

REASON_ALLOWED = "retry_allowed"
REASON_MAX_ATTEMPTS = "max_attempts_exhausted"
REASON_NO_RULE = "no_matching_rule"
REASON_FORBIDDEN = "rule_forbids_retry"
REASON_NON_IDEMPOTENT = "non_idempotent_request"
REASON_DEADLINE = "deadline_budget_exhausted"


def _check_status(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if not MIN_STATUS <= value <= MAX_STATUS:
        raise ValueError(f"{name} must be in {MIN_STATUS}..{MAX_STATUS}, got {value}")
    return value


def _check_finite_seconds(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must be >= 0, got {number}")
    return number


@dataclass(frozen=True)
class RetryRule:
    """Inclusive status range ``status_min..status_max`` with an action."""

    status_min: int
    status_max: int
    action: str

    def __post_init__(self) -> None:
        low = _check_status("status_min", self.status_min)
        high = _check_status("status_max", self.status_max)
        if low > high:
            raise ValueError(f"status_min {low} must be <= status_max {high}")
        if type(self.action) is not str:
            raise TypeError(f"action must be str, not {type(self.action).__name__}")
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {sorted(ACTIONS)}, got {self.action!r}")

    def matches(self, status_code: int) -> bool:
        return self.status_min <= status_code <= self.status_max


@dataclass(frozen=True)
class RetryPolicy:
    """Validated, deterministically ordered set of retry rules and limits."""

    rules: tuple[RetryRule, ...] = ()
    max_attempts: int = 3
    min_budget_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.rules, (tuple, list)):
            raise TypeError(f"rules must be a tuple or list, not {type(self.rules).__name__}")
        for index, rule in enumerate(self.rules):
            if not isinstance(rule, RetryRule):
                raise TypeError(
                    f"rules[{index}] must be RetryRule, not {type(rule).__name__}"
                )
        ordered = tuple(
            sorted(self.rules, key=lambda r: (r.status_min, r.status_max, r.action))
        )
        for previous, current in zip(ordered, ordered[1:]):
            if current.status_min <= previous.status_max:
                raise ValueError(
                    "overlapping rules: "
                    f"{previous.status_min}..{previous.status_max} and "
                    f"{current.status_min}..{current.status_max}"
                )
        object.__setattr__(self, "rules", ordered)

        if type(self.max_attempts) is not int:
            raise TypeError(
                f"max_attempts must be int, not {type(self.max_attempts).__name__}"
            )
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")
        object.__setattr__(
            self,
            "min_budget_seconds",
            _check_finite_seconds("min_budget_seconds", self.min_budget_seconds),
        )


@dataclass(frozen=True)
class RetryRequest:
    """One failed attempt: its status, idempotency, count and remaining budget."""

    status_code: int
    idempotent: bool
    attempt: int
    remaining_budget_seconds: float

    def __post_init__(self) -> None:
        _check_status("status_code", self.status_code)
        if type(self.idempotent) is not bool:
            raise TypeError(
                f"idempotent must be bool, not {type(self.idempotent).__name__}"
            )
        if type(self.attempt) is not int:
            raise TypeError(f"attempt must be int, not {type(self.attempt).__name__}")
        if self.attempt < 1:
            raise ValueError(f"attempt must be >= 1, got {self.attempt}")
        object.__setattr__(
            self,
            "remaining_budget_seconds",
            _check_finite_seconds("remaining_budget_seconds", self.remaining_budget_seconds),
        )


@dataclass(frozen=True)
class RetryDecision:
    """Outcome for one request: whether to retry, why, and the matched rule."""

    retry: bool
    reason: str
    rule: RetryRule | None = None


def evaluate_retry(policy: RetryPolicy, request: RetryRequest) -> RetryDecision:
    """Return the retry decision for ``request`` under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be RetryPolicy, not {type(policy).__name__}")
    if not isinstance(request, RetryRequest):
        raise TypeError(f"request must be RetryRequest, not {type(request).__name__}")

    if request.attempt >= policy.max_attempts:
        return RetryDecision(False, REASON_MAX_ATTEMPTS)

    rule = next((r for r in policy.rules if r.matches(request.status_code)), None)
    if rule is None:
        return RetryDecision(False, REASON_NO_RULE)
    if rule.action == NEVER:
        return RetryDecision(False, REASON_FORBIDDEN, rule)
    if rule.action == RETRY_IF_IDEMPOTENT and not request.idempotent:
        return RetryDecision(False, REASON_NON_IDEMPOTENT, rule)
    if request.remaining_budget_seconds < policy.min_budget_seconds:
        return RetryDecision(False, REASON_DEADLINE, rule)
    return RetryDecision(True, REASON_ALLOWED, rule)


def evaluate_retries(
    policy: RetryPolicy, requests: Sequence[RetryRequest]
) -> tuple[RetryDecision, ...]:
    """Evaluate each request in input order; every element must be a ``RetryRequest``."""
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be RetryPolicy, not {type(policy).__name__}")
    if not isinstance(requests, (tuple, list)):
        raise TypeError(f"requests must be a tuple or list, not {type(requests).__name__}")
    for index, request in enumerate(requests):
        if not isinstance(request, RetryRequest):
            raise TypeError(
                f"requests[{index}] must be RetryRequest, not {type(request).__name__}"
            )
    return tuple(evaluate_retry(policy, request) for request in requests)


__all__ = [
    "ACTIONS",
    "NEVER",
    "RETRY",
    "RETRY_IF_IDEMPOTENT",
    "RetryDecision",
    "RetryPolicy",
    "RetryRequest",
    "RetryRule",
    "evaluate_retries",
    "evaluate_retry",
]
