"""Track outbound operational webhook deliveries through retries to a final status.

A :class:`WebhookDeliveryTracker` holds one delivery per registered webhook
event and records every send attempt against it.  Each attempt response is
classified with :func:`classify_response`:

- ``success``: any 2xx status code; the delivery becomes ``delivered``;
- ``permanent``: a 4xx status code other than 408 and 429; the delivery
  becomes ``failed`` without further retries;
- ``retryable``: a 5xx, 408 or 429 status code, or a transport error (no
  status code); the delivery becomes ``retrying`` with a backoff computed by
  :class:`RetryPolicy`, or ``exhausted`` once ``max_attempts`` is reached.

``delivered``, ``failed`` and ``exhausted`` are terminal: further attempts are
rejected.  Timestamps are caller-supplied seconds, so no clock is read and
identical inputs always produce identical snapshots, summaries and reports.
Only the Python standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "DELIVERED",
    "EXHAUSTED",
    "FAILED",
    "PENDING",
    "PERMANENT",
    "RETRYABLE",
    "RETRYING",
    "SIGN_OFF",
    "STATUSES",
    "SUCCESS",
    "TERMINAL_STATUSES",
    "DeliveryAttempt",
    "DeliveryRecord",
    "RetryPolicy",
    "WebhookDeliveryTracker",
    "classify_response",
    "render_report",
]

PENDING = "pending"
RETRYING = "retrying"
DELIVERED = "delivered"
FAILED = "failed"
EXHAUSTED = "exhausted"
STATUSES: tuple[str, ...] = (PENDING, RETRYING, DELIVERED, FAILED, EXHAUSTED)
TERMINAL_STATUSES: frozenset[str] = frozenset({DELIVERED, FAILED, EXHAUSTED})

SUCCESS = "success"
RETRYABLE = "retryable"
PERMANENT = "permanent"

# 4xx codes that signal a temporary condition on the receiving side.
_RETRYABLE_CLIENT_CODES: frozenset[int] = frozenset({408, 429})

SIGN_OFF = "The Ormas team"


def _check_text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _check_time(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return float(value)


def classify_response(status_code: int | None) -> str:
    """Classify an attempt response as ``success``, ``retryable`` or ``permanent``.

    ``None`` stands for a transport error (timeout, refused connection) and is
    retryable.  Codes outside 100-599 are rejected.
    """
    if status_code is None:
        return RETRYABLE
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        raise TypeError("status_code must be an int or None")
    if not 100 <= status_code <= 599:
        raise ValueError(f"status_code must be between 100 and 599, got {status_code}")
    if 200 <= status_code <= 299:
        return SUCCESS
    if status_code >= 500 or status_code in _RETRYABLE_CLIENT_CODES:
        return RETRYABLE
    return PERMANENT


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff policy for retryable delivery failures.

    The delay after the ``n``-th failed attempt is
    ``base_delay_s * multiplier ** (n - 1)``, capped at ``max_delay_s``.
    """

    max_attempts: int = 5
    base_delay_s: float = 30.0
    multiplier: float = 2.0
    max_delay_s: float = 3600.0

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise TypeError("max_attempts must be an int")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        base = _check_time(self.base_delay_s, "base_delay_s")
        multiplier = _check_time(self.multiplier, "multiplier")
        cap = _check_time(self.max_delay_s, "max_delay_s")
        if multiplier < 1:
            raise ValueError("multiplier must be at least 1")
        if cap < base:
            raise ValueError("max_delay_s must be at least base_delay_s")

    def delay_after(self, failed_attempts: int) -> float:
        """Seconds to wait before retrying after ``failed_attempts`` failures."""
        if isinstance(failed_attempts, bool) or not isinstance(failed_attempts, int):
            raise TypeError("failed_attempts must be an int")
        if failed_attempts < 1:
            raise ValueError("failed_attempts must be at least 1")
        # Stop growing once the cap is reached so large counts cannot overflow.
        delay = float(self.base_delay_s)
        for _ in range(failed_attempts - 1):
            if delay >= self.max_delay_s:
                break
            delay *= self.multiplier
        return min(delay, float(self.max_delay_s))


@dataclass(frozen=True)
class DeliveryAttempt:
    """One send attempt: when it happened, its response and its classification."""

    number: int
    at_s: float
    status_code: int | None
    outcome: str
    error: str = ""


@dataclass(frozen=True)
class DeliveryRecord:
    """Immutable snapshot of one webhook delivery."""

    delivery_id: str
    endpoint: str
    event: str
    created_at_s: float
    status: str
    attempts: tuple[DeliveryAttempt, ...]
    next_retry_at_s: float | None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def last_attempt(self) -> DeliveryAttempt | None:
        return self.attempts[-1] if self.attempts else None


class WebhookDeliveryTracker:
    """Record webhook delivery attempts and derive each delivery's status."""

    def __init__(self, policy: RetryPolicy | None = None) -> None:
        if policy is not None and not isinstance(policy, RetryPolicy):
            raise TypeError("policy must be a RetryPolicy")
        self._policy = policy or RetryPolicy()
        self._records: dict[str, DeliveryRecord] = {}

    @property
    def policy(self) -> RetryPolicy:
        return self._policy

    def register(self, delivery_id: str, endpoint: str, event: str, created_at_s: float) -> DeliveryRecord:
        """Start tracking a new delivery in the ``pending`` status."""
        delivery_id = _check_text(delivery_id, "delivery_id")
        if delivery_id in self._records:
            raise ValueError(f"delivery {delivery_id!r} is already registered")
        record = DeliveryRecord(
            delivery_id=delivery_id,
            endpoint=_check_text(endpoint, "endpoint"),
            event=_check_text(event, "event"),
            created_at_s=_check_time(created_at_s, "created_at_s"),
            status=PENDING,
            attempts=(),
            next_retry_at_s=None,
        )
        self._records[delivery_id] = record
        return record

    def record_attempt(
        self,
        delivery_id: str,
        at_s: float,
        status_code: int | None = None,
        error: str = "",
    ) -> DeliveryRecord:
        """Record one attempt and return the updated delivery snapshot.

        Raises ``KeyError`` for unknown deliveries and ``ValueError`` for
        attempts on terminal deliveries, attempts earlier than the previous
        event, or retries sent before the backoff delay elapsed.
        """
        record = self.get(delivery_id)
        if record.is_terminal:
            raise ValueError(f"delivery {record.delivery_id!r} is already {record.status}")
        at = _check_time(at_s, "at_s")
        previous = record.last_attempt
        earliest = previous.at_s if previous else record.created_at_s
        if at < earliest:
            raise ValueError(f"at_s {at} is earlier than the previous event at {earliest}")
        if record.next_retry_at_s is not None and at < record.next_retry_at_s:
            raise ValueError(f"retry at {at} is before the backoff ends at {record.next_retry_at_s}")
        if not isinstance(error, str):
            raise TypeError("error must be a string")

        outcome = classify_response(status_code)
        attempt = DeliveryAttempt(
            number=len(record.attempts) + 1,
            at_s=at,
            status_code=status_code,
            outcome=outcome,
            error=error.strip(),
        )
        next_retry_at: float | None = None
        if outcome == SUCCESS:
            status = DELIVERED
        elif outcome == PERMANENT:
            status = FAILED
        elif attempt.number >= self._policy.max_attempts:
            status = EXHAUSTED
        else:
            status = RETRYING
            next_retry_at = at + self._policy.delay_after(attempt.number)

        updated = DeliveryRecord(
            delivery_id=record.delivery_id,
            endpoint=record.endpoint,
            event=record.event,
            created_at_s=record.created_at_s,
            status=status,
            attempts=record.attempts + (attempt,),
            next_retry_at_s=next_retry_at,
        )
        self._records[record.delivery_id] = updated
        return updated

    def get(self, delivery_id: str) -> DeliveryRecord:
        """Return the snapshot for ``delivery_id``; raise ``KeyError`` if unknown."""
        delivery_id = _check_text(delivery_id, "delivery_id")
        try:
            return self._records[delivery_id]
        except KeyError:
            raise KeyError(f"unknown delivery {delivery_id!r}") from None

    def records(self) -> tuple[DeliveryRecord, ...]:
        """All delivery snapshots, sorted by delivery id."""
        return tuple(self._records[key] for key in sorted(self._records))

    def due(self, now_s: float) -> tuple[DeliveryRecord, ...]:
        """Deliveries that may be sent at ``now_s``: pending ones and retries whose backoff ended."""
        now = _check_time(now_s, "now_s")
        return tuple(
            record
            for record in self.records()
            if record.status == PENDING
            or (record.status == RETRYING and record.next_retry_at_s is not None and record.next_retry_at_s <= now)
        )

    def summary(self) -> dict[str, int]:
        """Count deliveries per status, with every status present in :data:`STATUSES` order."""
        counts = {status: 0 for status in STATUSES}
        for record in self._records.values():
            counts[record.status] += 1
        return counts


def render_report(tracker: WebhookDeliveryTracker) -> str:
    """Render a Markdown delivery report for operators, signed by the team."""
    if not isinstance(tracker, WebhookDeliveryTracker):
        raise TypeError("tracker must be a WebhookDeliveryTracker")
    counts = tracker.summary()
    lines = [
        "# Webhook delivery report",
        "",
        " | ".join(f"{status}: {counts[status]}" for status in STATUSES),
        "",
    ]
    records = tracker.records()
    if records:
        lines.append("| Delivery | Event | Endpoint | Status | Attempts | Last response |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for record in records:
            last = record.last_attempt
            if last is None:
                response = "-"
            elif last.status_code is None:
                response = f"error: {last.error}" if last.error else "error"
            else:
                response = str(last.status_code)
            lines.append(
                f"| {record.delivery_id} | {record.event} | {record.endpoint} "
                f"| {record.status} | {len(record.attempts)} | {response} |"
            )
    else:
        lines.append("No deliveries tracked.")
    lines.extend(["", f"-- {SIGN_OFF}"])
    return "\n".join(lines) + "\n"
