"""Deterministic token-bucket rate limiting.

A :class:`TokenBucket` starts full, holds at most ``capacity`` tokens and
regains ``refill_rate`` tokens per second.  It never reads a clock: every call
takes a monotonic timestamp in seconds supplied by the caller, so the same
sequence of calls always produces the same results.

Timestamps may start anywhere (including below zero) but must never decrease;
equal timestamps are allowed.  A call that raises leaves the bucket unchanged.
Arithmetic is ordinary binary floating point with no rounding or tolerance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one :meth:`TokenBucket.try_acquire` call.

    ``remaining`` is the number of tokens in the bucket after the call.
    ``retry_after`` is ``0.0`` when the request was allowed, the number of
    seconds until enough tokens will have refilled when it was denied, or
    ``None`` when it asked for more than ``capacity`` and can never succeed.
    """

    allowed: bool
    remaining: float
    retry_after: float | None


class TokenBucket:
    """A token bucket driven by caller-supplied monotonic timestamps."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Create a full bucket.

        Raises ``TypeError`` if an argument is not an ``int`` or ``float``
        (``bool`` is rejected) and ``ValueError`` if it is not finite and
        greater than zero.
        """
        self._capacity = _require_positive("capacity", capacity)
        self._refill_rate = _require_positive("refill_rate", refill_rate)
        # Level as of the last successful acquisition.  Denied requests and
        # queries do not rewrite it, so polling cannot accumulate rounding error.
        self._tokens = self._capacity
        self._tokens_at: float | None = None
        self._last_seen: float | None = None

    @property
    def capacity(self) -> float:
        """Maximum number of tokens the bucket can hold."""
        return self._capacity

    @property
    def refill_rate(self) -> float:
        """Tokens regained per second."""
        return self._refill_rate

    def available(self, timestamp: float) -> float:
        """Return the number of tokens in the bucket at ``timestamp``.

        No tokens are consumed, but ``timestamp`` counts as observed: later
        calls may not use an earlier one.

        Raises ``TypeError`` if ``timestamp`` is not an ``int`` or ``float``
        and ``ValueError`` if it is not finite or is earlier than a previously
        observed timestamp.
        """
        now = self._require_timestamp(timestamp)
        self._last_seen = now
        return self._level_at(now)

    def try_acquire(self, timestamp: float, tokens: float = 1.0) -> AcquireResult:
        """Consume ``tokens`` at ``timestamp`` if the bucket holds enough.

        The request is all or nothing: a denied request consumes no tokens.

        Raises ``TypeError`` if an argument is not an ``int`` or ``float`` and
        ``ValueError`` if ``tokens`` is not finite and greater than zero, or
        ``timestamp`` is not finite or is earlier than a previously observed
        timestamp.
        """
        requested = _require_positive("tokens", tokens)
        now = self._require_timestamp(timestamp)
        self._last_seen = now
        level = self._level_at(now)

        if requested <= level:
            self._tokens = level - requested
            self._tokens_at = now
            return AcquireResult(allowed=True, remaining=self._tokens, retry_after=0.0)

        retry_after = None
        if requested <= self._capacity:
            retry_after = (requested - level) / self._refill_rate
        return AcquireResult(allowed=False, remaining=level, retry_after=retry_after)

    def _level_at(self, now: float) -> float:
        if self._tokens_at is None:
            return self._tokens
        refilled = (now - self._tokens_at) * self._refill_rate
        return min(self._capacity, self._tokens + refilled)

    def _require_timestamp(self, timestamp: float) -> float:
        now = _require_finite("timestamp", timestamp)
        if self._last_seen is not None and now < self._last_seen:
            raise ValueError("timestamp must not be earlier than a previous timestamp")
        return now


def _require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return number
