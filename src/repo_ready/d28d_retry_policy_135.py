"""Evaluate structured retry policies for failed HTTP requests (variant d28d-135).

Pure standard library.  A :class:`RetryPolicy` describes which HTTP status
codes may be retried, how many attempts are allowed and how the exponential
backoff delay grows.  :func:`evaluate_retry` decides whether one failed
attempt should be retried, considering:

- the HTTP ``status`` of the response (100-599);
- the 1-based ``attempt`` number that produced it;
- whether the request is ``idempotent``: non-idempotent requests are only
  retried for statuses in ``policy.unprocessed_statuses``, which signal the
  server did not act on the request;
- the ``remaining_ms`` deadline budget: a retry whose backoff delay does not
  fit in the budget is not attempted.

Checks run in that order and the first failing one names the decision's
``reason`` (see :data:`REASONS`).  :func:`evaluate_retries` applies the same
logic to a batch of mapping records and returns decisions ordered by request
id and attempt, so the output is independent of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_RETRYABLE_STATUSES",
    "DEFAULT_UNPROCESSED_STATUSES",
    "REASONS",
    "RetryDecision",
    "RetryPolicy",
    "evaluate_retries",
    "evaluate_retry",
]

DEFAULT_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
DEFAULT_UNPROCESSED_STATUSES = frozenset({425, 429, 503})

#: Every decision reason, in the order the checks are applied.
REASONS = (
    "not_error",
    "status_not_retryable",
    "not_idempotent",
    "attempts_exhausted",
    "deadline_exceeded",
    "retry",
)

_RECORD_FIELDS = ("id", "status", "attempt", "idempotent", "remaining_ms")


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_status(value: object, name: str = "status") -> int:
    status = _require_int(value, name, 100)
    if status > 599:
        raise ValueError(f"{name} must be an HTTP status code (100-599), got {status}")
    return status


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _status_set(values: Iterable[object], name: str) -> frozenset[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be an iterable of status codes")
    return frozenset(_require_status(value, name) for value in values)


@dataclass(frozen=True)
class RetryPolicy:
    """Retry limits and exponential backoff; delays are whole milliseconds."""

    max_attempts: int = 3
    base_delay_ms: int = 100
    max_delay_ms: int = 10_000
    multiplier: float = 2.0
    retryable_statuses: frozenset[int] = field(default=DEFAULT_RETRYABLE_STATUSES)
    unprocessed_statuses: frozenset[int] = field(default=DEFAULT_UNPROCESSED_STATUSES)

    def __post_init__(self) -> None:
        _require_int(self.max_attempts, "max_attempts", 1)
        _require_int(self.base_delay_ms, "base_delay_ms", 0)
        _require_int(self.max_delay_ms, "max_delay_ms", self.base_delay_ms)
        if isinstance(self.multiplier, bool) or not isinstance(self.multiplier, (int, float)):
            raise ValueError(f"multiplier must be a number, got {self.multiplier!r}")
        if not 1.0 <= self.multiplier < float("inf"):
            raise ValueError(f"multiplier must be finite and >= 1, got {self.multiplier}")
        retryable = _status_set(self.retryable_statuses, "retryable_statuses")
        unprocessed = _status_set(self.unprocessed_statuses, "unprocessed_statuses")
        if not unprocessed <= retryable:
            extra = ", ".join(str(s) for s in sorted(unprocessed - retryable))
            raise ValueError(f"unprocessed_statuses not in retryable_statuses: {extra}")
        object.__setattr__(self, "retryable_statuses", retryable)
        object.__setattr__(self, "unprocessed_statuses", unprocessed)

    def delay_ms(self, attempt: int) -> int:
        """Backoff before the retry that follows ``attempt``, capped at ``max_delay_ms``."""
        _require_int(attempt, "attempt", 1)
        delay = float(self.base_delay_ms)
        for _ in range(attempt - 1):
            delay *= self.multiplier
            if delay >= self.max_delay_ms:
                return self.max_delay_ms
        return int(delay)


@dataclass(frozen=True)
class RetryDecision:
    """Outcome for one failed attempt; ``delay_ms`` is set only when retrying."""

    request_id: str
    status: int
    attempt: int
    retry: bool
    delay_ms: int | None
    reason: str


def evaluate_retry(
    policy: RetryPolicy,
    *,
    status: int,
    attempt: int,
    idempotent: bool,
    remaining_ms: int,
    request_id: str = "",
) -> RetryDecision:
    """Decide whether the request that returned ``status`` on ``attempt`` is retried."""
    if not isinstance(policy, RetryPolicy):
        raise ValueError(f"policy must be a RetryPolicy, got {policy!r}")
    if not isinstance(request_id, str):
        raise ValueError(f"request_id must be a str, got {request_id!r}")
    _require_status(status)
    _require_int(attempt, "attempt", 1)
    _require_bool(idempotent, "idempotent")
    _require_int(remaining_ms, "remaining_ms", 0)

    def decide(reason: str, delay: int | None = None) -> RetryDecision:
        return RetryDecision(request_id, status, attempt, reason == "retry", delay, reason)

    if status < 400:
        return decide("not_error")
    if status not in policy.retryable_statuses:
        return decide("status_not_retryable")
    if not idempotent and status not in policy.unprocessed_statuses:
        return decide("not_idempotent")
    if attempt >= policy.max_attempts:
        return decide("attempts_exhausted")
    delay = policy.delay_ms(attempt)
    if delay > remaining_ms:
        return decide("deadline_exceeded")
    return decide("retry", delay)


def evaluate_retries(
    policy: RetryPolicy, records: Iterable[Mapping[str, object]]
) -> list[RetryDecision]:
    """Evaluate each record and return decisions ordered by request id, then attempt.

    Each record needs ``id`` (non-empty str), ``status``, ``attempt``,
    ``idempotent`` and ``remaining_ms``; other keys are ignored.  A malformed
    record or a repeated ``(id, attempt)`` pair raises :class:`ValueError`.
    """
    decisions: dict[tuple[str, int], RetryDecision] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {record!r}")
        missing = [name for name in _RECORD_FIELDS if name not in record]
        if missing:
            raise ValueError(f"record {index} is missing {', '.join(missing)}")
        request_id = record["id"]
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError(f"record {index} id must be a non-empty str, got {request_id!r}")
        try:
            decision = evaluate_retry(
                policy,
                status=record["status"],  # type: ignore[arg-type]
                attempt=record["attempt"],  # type: ignore[arg-type]
                idempotent=record["idempotent"],  # type: ignore[arg-type]
                remaining_ms=record["remaining_ms"],  # type: ignore[arg-type]
                request_id=request_id.strip(),
            )
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from None
        key = (decision.request_id, decision.attempt)
        if key in decisions:
            raise ValueError(f"record {index} repeats id {key[0]!r} attempt {key[1]}")
        decisions[key] = decision
    return [decisions[key] for key in sorted(decisions)]
