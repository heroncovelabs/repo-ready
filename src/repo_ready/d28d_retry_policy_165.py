"""Evaluate whether a failed HTTP request should be retried (variant d28d-165).

A :class:`RetryPolicy` describes which status codes are retryable, which of
those are also safe to retry for non-idempotent requests, how many attempts
are allowed and how the exponential backoff delay grows.  :func:`evaluate`
turns one :class:`RetryRequest` into a :class:`RetryDecision`, and
:func:`evaluate_records` validates raw mapping records and returns decisions
sorted by ``request_id`` so the output is deterministic regardless of input
order.

Checks are applied in a fixed order and the first one that fails names the
:class:`RetryReason`:

1. a status below 400 is not an error and is never retried;
2. a request that has used ``max_attempts`` attempts is not retried;
3. a status outside ``retryable_statuses`` is not retried;
4. a non-idempotent request is only retried for ``non_idempotent_statuses``;
5. the backoff delay must be strictly less than the remaining deadline budget,
   so there is time left for the retried attempt itself.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

_MIN_STATUS = 100
_MAX_STATUS = 599
_FIRST_ERROR_STATUS = 400
_RECORD_KEYS = frozenset(
    {"request_id", "status", "attempt", "idempotent", "remaining_budget_s"}
)


class RetryPolicyError(ValueError):
    """Raised for malformed policies, requests or records."""


class RetryReason(StrEnum):
    """Why :func:`evaluate` did or did not schedule a retry."""

    RETRYABLE = "retryable"
    NOT_AN_ERROR = "not_an_error"
    ATTEMPTS_EXHAUSTED = "attempts_exhausted"
    STATUS_NOT_RETRYABLE = "status_not_retryable"
    NOT_IDEMPOTENT = "not_idempotent"
    BUDGET_EXHAUSTED = "budget_exhausted"


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryPolicyError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise RetryPolicyError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_seconds(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryPolicyError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise RetryPolicyError(
            f"{name} must be a finite number >= 0, got {value!r}"
        )
    return float(value)


def _require_status(name: str, value: object) -> int:
    status = _require_int(name, value, _MIN_STATUS)
    if status > _MAX_STATUS:
        raise RetryPolicyError(
            f"{name} must be between {_MIN_STATUS} and {_MAX_STATUS}, got {status}"
        )
    return status


def _status_set(name: str, values: Iterable[int]) -> frozenset[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise RetryPolicyError(f"{name} must be an iterable of status codes")
    statuses = frozenset(_require_status(name, value) for value in values)
    for status in statuses:
        if status < _FIRST_ERROR_STATUS:
            raise RetryPolicyError(
                f"{name} may only contain error statuses (>= 400), got {status}"
            )
    return statuses


@dataclass(frozen=True)
class RetryPolicy:
    """Retry rules shared by every evaluated request.

    The delay before retry ``n`` (``n`` = attempts already made) is
    ``base_delay_s * backoff_multiplier ** (n - 1)``, capped at
    ``max_delay_s``.  ``non_idempotent_statuses`` must be a subset of
    ``retryable_statuses``.
    """

    max_attempts: int = 3
    retryable_statuses: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
    non_idempotent_statuses: frozenset[int] = frozenset({429, 503})
    base_delay_s: float = 0.5
    backoff_multiplier: float = 2.0
    max_delay_s: float = 30.0

    def __post_init__(self) -> None:
        _require_int("max_attempts", self.max_attempts, 1)
        retryable = _status_set("retryable_statuses", self.retryable_statuses)
        non_idempotent = _status_set(
            "non_idempotent_statuses", self.non_idempotent_statuses
        )
        extra = non_idempotent - retryable
        if extra:
            raise RetryPolicyError(
                "non_idempotent_statuses must be a subset of retryable_statuses, "
                f"extra: {sorted(extra)}"
            )
        base = _require_seconds("base_delay_s", self.base_delay_s)
        multiplier = _require_seconds("backoff_multiplier", self.backoff_multiplier)
        if multiplier < 1:
            raise RetryPolicyError(
                f"backoff_multiplier must be >= 1, got {self.backoff_multiplier!r}"
            )
        cap = _require_seconds("max_delay_s", self.max_delay_s)
        if cap < base:
            raise RetryPolicyError("max_delay_s must be >= base_delay_s")
        object.__setattr__(self, "retryable_statuses", retryable)
        object.__setattr__(self, "non_idempotent_statuses", non_idempotent)
        object.__setattr__(self, "base_delay_s", base)
        object.__setattr__(self, "backoff_multiplier", multiplier)
        object.__setattr__(self, "max_delay_s", cap)

    def backoff_delay(self, attempt: int) -> float:
        """Return the capped delay before retrying after ``attempt`` attempts."""
        _require_int("attempt", attempt, 1)
        if self.base_delay_s == 0:
            return 0.0
        try:
            growth = self.backoff_multiplier ** (attempt - 1)
        except OverflowError:
            return self.max_delay_s
        return min(self.base_delay_s * growth, self.max_delay_s)


@dataclass(frozen=True)
class RetryRequest:
    """The outcome of the latest attempt of one request.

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
        _require_status("status", self.status)
        _require_int("attempt", self.attempt, 1)
        if not isinstance(self.idempotent, bool):
            raise RetryPolicyError(
                f"idempotent must be a bool, got {self.idempotent!r}"
            )
        budget = _require_seconds("remaining_budget_s", self.remaining_budget_s)
        object.__setattr__(self, "remaining_budget_s", budget)


@dataclass(frozen=True)
class RetryDecision:
    """Whether to retry a request and, if so, how long to wait first.

    ``delay_s`` is ``0.0`` whenever ``retry`` is false.
    """

    request_id: str
    retry: bool
    delay_s: float
    reason: RetryReason


def evaluate(policy: RetryPolicy, request: RetryRequest) -> RetryDecision:
    """Decide whether ``request`` should be retried under ``policy``."""
    if not isinstance(policy, RetryPolicy):
        raise RetryPolicyError("policy must be a RetryPolicy")
    if not isinstance(request, RetryRequest):
        raise RetryPolicyError("request must be a RetryRequest")

    def decline(reason: RetryReason) -> RetryDecision:
        return RetryDecision(request.request_id, False, 0.0, reason)

    if request.status < _FIRST_ERROR_STATUS:
        return decline(RetryReason.NOT_AN_ERROR)
    if request.attempt >= policy.max_attempts:
        return decline(RetryReason.ATTEMPTS_EXHAUSTED)
    if request.status not in policy.retryable_statuses:
        return decline(RetryReason.STATUS_NOT_RETRYABLE)
    if not request.idempotent and request.status not in policy.non_idempotent_statuses:
        return decline(RetryReason.NOT_IDEMPOTENT)
    delay = policy.backoff_delay(request.attempt)
    if delay >= request.remaining_budget_s:
        return decline(RetryReason.BUDGET_EXHAUSTED)
    return RetryDecision(request.request_id, True, delay, RetryReason.RETRYABLE)


def parse_record(record: Mapping[str, object]) -> RetryRequest:
    """Build a :class:`RetryRequest` from a mapping with exactly the known keys."""
    if not isinstance(record, Mapping):
        raise RetryPolicyError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = _RECORD_KEYS - keys
    if missing:
        raise RetryPolicyError(f"record is missing keys: {sorted(missing)}")
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise RetryPolicyError(f"record has unknown keys: {sorted(map(str, unknown))}")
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
    """Validate ``records`` and return their decisions sorted by ``request_id``.

    Malformed records and duplicate request ids raise :class:`RetryPolicyError`
    naming the offending record index; an empty input yields an empty tuple.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise RetryPolicyError("records must be an iterable of mappings")
    requests: dict[str, RetryRequest] = {}
    for index, record in enumerate(records):
        try:
            request = parse_record(record)
        except RetryPolicyError as exc:
            raise RetryPolicyError(f"record {index}: {exc}") from exc
        if request.request_id in requests:
            raise RetryPolicyError(
                f"record {index}: duplicate request_id {request.request_id!r}"
            )
        requests[request.request_id] = request
    return tuple(evaluate(policy, requests[key]) for key in sorted(requests))
