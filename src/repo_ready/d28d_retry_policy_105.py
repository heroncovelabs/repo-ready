"""Evaluate whether a failed HTTP request should be retried (variant d28d-105).

A :class:`RetryPolicy` names the status codes that may be retried, which of
them are only safe to retry for idempotent requests, the attempt limit and an
exponential backoff schedule.  :func:`evaluate` turns one
:class:`RetryRequest` into a :class:`RetryDecision`; :func:`parse_request`
builds a request from a plain mapping, and :func:`evaluate_records` does both
for a batch, returning decisions ordered by ``request_id``.

Checks run in a fixed order and the first failing one gives the reason:

1. the status must be listed in the policy (``status_not_retryable``);
2. idempotent-only statuses need ``idempotent=True`` (``requires_idempotency``);
3. ``attempt`` must be below ``max_attempts`` (``attempts_exhausted``);
4. the backoff delay must be strictly less than the remaining deadline budget,
   so a retry always has some time left to run (``budget_exhausted``).

All validation errors raise :class:`RetryPolicyError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

MIN_STATUS = 100
MAX_STATUS = 599

REASON_RETRY = "retry"
REASON_STATUS_NOT_RETRYABLE = "status_not_retryable"
REASON_REQUIRES_IDEMPOTENCY = "requires_idempotency"
REASON_ATTEMPTS_EXHAUSTED = "attempts_exhausted"
REASON_BUDGET_EXHAUSTED = "budget_exhausted"

_RECORD_FIELDS = frozenset({"request_id", "status", "attempt", "idempotent", "remaining_budget_s"})


class RetryPolicyError(ValueError):
    """Raised for malformed policies, requests or records."""


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryPolicyError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise RetryPolicyError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_float(name: str, value: object, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryPolicyError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise RetryPolicyError(f"{name} must be finite, got {value}")
    if value < minimum:
        raise RetryPolicyError(f"{name} must be >= {minimum}, got {value}")
    return float(value)


def _check_status(name: str, value: object) -> int:
    status = _check_int(name, value, MIN_STATUS)
    if status > MAX_STATUS:
        raise RetryPolicyError(f"{name} must be <= {MAX_STATUS}, got {status}")
    return status


def _check_statuses(name: str, values: object) -> frozenset[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise RetryPolicyError(f"{name} must be a collection of status codes")
    return frozenset(_check_status(name, value) for value in values)


@dataclass(frozen=True)
class RetryPolicy:
    """Which statuses to retry, how often, and how long to back off.

    ``retryable_statuses`` are retried for any request;
    ``idempotent_statuses`` only when the request is idempotent.  The two sets
    must be disjoint.  The delay before retry ``n`` (``n`` = attempts already
    made) is ``base_delay_s * multiplier ** (n - 1)`` capped at
    ``max_delay_s``.
    """

    retryable_statuses: frozenset[int] = frozenset({429, 503})
    idempotent_statuses: frozenset[int] = frozenset({500, 502, 504})
    max_attempts: int = 3
    base_delay_s: float = 0.5
    multiplier: float = 2.0
    max_delay_s: float = 30.0

    def __post_init__(self) -> None:
        retryable = _check_statuses("retryable_statuses", self.retryable_statuses)
        idempotent = _check_statuses("idempotent_statuses", self.idempotent_statuses)
        overlap = retryable & idempotent
        if overlap:
            raise RetryPolicyError(
                f"statuses listed as both retryable and idempotent-only: {sorted(overlap)}"
            )
        object.__setattr__(self, "retryable_statuses", retryable)
        object.__setattr__(self, "idempotent_statuses", idempotent)
        _check_int("max_attempts", self.max_attempts, 1)
        object.__setattr__(self, "base_delay_s", _check_float("base_delay_s", self.base_delay_s, 0.0))
        object.__setattr__(self, "multiplier", _check_float("multiplier", self.multiplier, 1.0))
        object.__setattr__(self, "max_delay_s", _check_float("max_delay_s", self.max_delay_s, 0.0))
        if self.max_delay_s < self.base_delay_s:
            raise RetryPolicyError("max_delay_s must be >= base_delay_s")

    def delay_for(self, attempt: int) -> float:
        """Backoff in seconds before the retry that follows ``attempt``."""
        _check_int("attempt", attempt, 1)
        if self.base_delay_s == 0.0:
            return 0.0
        # Compare exponents in log space so huge attempt counts cannot overflow.
        if self.multiplier > 1.0:
            limit = math.log(self.max_delay_s / self.base_delay_s, self.multiplier)
            if attempt - 1 >= limit:
                return self.max_delay_s
        return min(self.base_delay_s * self.multiplier ** (attempt - 1), self.max_delay_s)


@dataclass(frozen=True)
class RetryRequest:
    """The outcome of one attempt of a request.

    ``attempt`` counts attempts already made (the first try is ``1``) and
    ``remaining_budget_s`` is the time left before the caller's deadline.
    """

    request_id: str
    status: int
    attempt: int
    idempotent: bool
    remaining_budget_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise RetryPolicyError("request_id must be a non-empty string")
        _check_status("status", self.status)
        _check_int("attempt", self.attempt, 1)
        if not isinstance(self.idempotent, bool):
            raise RetryPolicyError(f"idempotent must be a bool, got {self.idempotent!r}")
        object.__setattr__(
            self,
            "remaining_budget_s",
            _check_float("remaining_budget_s", self.remaining_budget_s, 0.0),
        )


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry ``request_id``, after how long, and why."""

    request_id: str
    retry: bool
    delay_s: float
    reason: str


def evaluate(policy: RetryPolicy, request: RetryRequest) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise RetryPolicyError("policy must be a RetryPolicy")
    if not isinstance(request, RetryRequest):
        raise RetryPolicyError("request must be a RetryRequest")

    def decline(reason: str) -> RetryDecision:
        return RetryDecision(request.request_id, False, 0.0, reason)

    if request.status in policy.idempotent_statuses:
        if not request.idempotent:
            return decline(REASON_REQUIRES_IDEMPOTENCY)
    elif request.status not in policy.retryable_statuses:
        return decline(REASON_STATUS_NOT_RETRYABLE)
    if request.attempt >= policy.max_attempts:
        return decline(REASON_ATTEMPTS_EXHAUSTED)
    delay = policy.delay_for(request.attempt)
    if delay >= request.remaining_budget_s:
        return decline(REASON_BUDGET_EXHAUSTED)
    return RetryDecision(request.request_id, True, delay, REASON_RETRY)


def parse_request(record: Mapping[str, object]) -> RetryRequest:
    """Build a :class:`RetryRequest` from a mapping with exactly the request fields."""
    if not isinstance(record, Mapping):
        raise RetryPolicyError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = _RECORD_FIELDS - keys
    if missing:
        raise RetryPolicyError(f"record is missing fields: {sorted(missing)}")
    unknown = keys - _RECORD_FIELDS
    if unknown:
        raise RetryPolicyError(f"record has unknown fields: {sorted(map(str, unknown))}")
    return RetryRequest(
        request_id=record["request_id"],  # type: ignore[arg-type]
        status=record["status"],  # type: ignore[arg-type]
        attempt=record["attempt"],  # type: ignore[arg-type]
        idempotent=record["idempotent"],  # type: ignore[arg-type]
        remaining_budget_s=record["remaining_budget_s"],  # type: ignore[arg-type]
    )


def evaluate_records(
    policy: RetryPolicy, records: Iterable[Mapping[str, object]]
) -> tuple[RetryDecision, ...]:
    """Parse and evaluate ``records``, returning decisions sorted by ``request_id``.

    Duplicate request ids are rejected; an empty input yields an empty tuple.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise RetryPolicyError("records must be an iterable of mappings")
    requests: dict[str, RetryRequest] = {}
    for index, record in enumerate(records):
        try:
            request = parse_request(record)
        except RetryPolicyError as exc:
            raise RetryPolicyError(f"record {index}: {exc}") from None
        if request.request_id in requests:
            raise RetryPolicyError(f"record {index}: duplicate request_id {request.request_id!r}")
        requests[request.request_id] = request
    return tuple(evaluate(policy, requests[key]) for key in sorted(requests))
