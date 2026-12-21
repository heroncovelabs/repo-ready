"""Exponential backoff with deterministic jitter for job polling loops.

The bot bridge polls a job until it reaches a terminal status.  Each wait is
computed from a :class:`PollingPolicy`: the raw delay for attempt ``n``
(zero-based) is ``base_s * multiplier ** n`` capped at ``max_s``, then scaled
by a jitter factor in ``[1 - jitter_ratio, 1 + jitter_ratio)`` and capped at
``max_s`` again.

The jitter factor is derived from a SHA-256 digest of the job key and the
attempt number, so the same job always gets the same schedule (reproducible
in tests and logs) while different jobs polling the same public repo or
private repo are spread apart instead of hitting the service in lockstep.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out"}
)

_UNIT_SCALE = float(1 << 64)


class PollingScheduleError(ValueError):
    """Raised for an invalid polling policy, job key, attempt or status."""


def _require_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PollingScheduleError(f"{name} must be a number")
    if not math.isfinite(value):
        raise PollingScheduleError(f"{name} must be finite")


@dataclass(frozen=True)
class PollingPolicy:
    """Backoff parameters for one polling loop.

    ``max_attempts`` bounds the loop: once that many polls have been waited
    for, :func:`next_poll_delay` stops returning delays.
    """

    base_s: float = 1.0
    multiplier: float = 2.0
    max_s: float = 60.0
    jitter_ratio: float = 0.2
    max_attempts: int = 20

    def __post_init__(self) -> None:
        for name in ("base_s", "multiplier", "max_s", "jitter_ratio"):
            _require_finite(name, getattr(self, name))
        if self.base_s <= 0:
            raise PollingScheduleError("base_s must be positive")
        if self.multiplier < 1:
            raise PollingScheduleError("multiplier must be at least 1")
        if self.max_s < self.base_s:
            raise PollingScheduleError("max_s must be at least base_s")
        if not 0 <= self.jitter_ratio < 1:
            raise PollingScheduleError("jitter_ratio must be in [0, 1)")
        if isinstance(self.max_attempts, bool) or not isinstance(
            self.max_attempts, int
        ):
            raise PollingScheduleError("max_attempts must be an integer")
        if self.max_attempts < 1:
            raise PollingScheduleError("max_attempts must be at least 1")


def _validate_job_key(job_key: str) -> None:
    if not isinstance(job_key, str) or not job_key.strip():
        raise PollingScheduleError("job_key must be a non-empty string")


def _validate_attempt(attempt: int) -> None:
    if isinstance(attempt, bool) or not isinstance(attempt, int):
        raise PollingScheduleError("attempt must be an integer")
    if attempt < 0:
        raise PollingScheduleError("attempt must be non-negative")


def jitter_unit(job_key: str, attempt: int) -> float:
    """Return a deterministic value in ``[0, 1)`` for ``job_key`` and ``attempt``."""
    _validate_job_key(job_key)
    _validate_attempt(attempt)
    digest = hashlib.sha256(f"{job_key}\x00{attempt}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / _UNIT_SCALE


def base_delay(policy: PollingPolicy, attempt: int) -> float:
    """Return the un-jittered delay in seconds for ``attempt``, capped at ``max_s``."""
    _validate_attempt(attempt)
    if policy.multiplier == 1:
        return policy.base_s
    # Stop growing before the power can overflow a float.
    cap_exponent = math.log(policy.max_s / policy.base_s, policy.multiplier)
    if attempt >= cap_exponent:
        return policy.max_s
    return min(policy.base_s * policy.multiplier**attempt, policy.max_s)


def backoff_delay(policy: PollingPolicy, job_key: str, attempt: int) -> float:
    """Return the jittered delay in seconds before poll ``attempt`` of ``job_key``."""
    raw = base_delay(policy, attempt)
    unit = jitter_unit(job_key, attempt)
    factor = 1 - policy.jitter_ratio + 2 * policy.jitter_ratio * unit
    return min(raw * factor, policy.max_s)


def backoff_schedule(policy: PollingPolicy, job_key: str) -> tuple[float, ...]:
    """Return every delay of the polling loop for ``job_key``, in order."""
    return tuple(
        backoff_delay(policy, job_key, attempt)
        for attempt in range(policy.max_attempts)
    )


def is_terminal(status: str) -> bool:
    """Return whether ``status`` ends the polling loop (case-insensitive)."""
    if not isinstance(status, str) or not status.strip():
        raise PollingScheduleError("status must be a non-empty string")
    return status.strip().lower() in TERMINAL_STATUSES


def next_poll_delay(
    policy: PollingPolicy, job_key: str, attempt: int, status: str
) -> float | None:
    """Return the wait before the next poll, or ``None`` when polling should stop.

    Polling stops when ``status`` is terminal or ``attempt`` has reached
    ``policy.max_attempts``.
    """
    _validate_job_key(job_key)
    _validate_attempt(attempt)
    if is_terminal(status) or attempt >= policy.max_attempts:
        return None
    return backoff_delay(policy, job_key, attempt)
