"""Deterministic token-bucket rate limiter driven by injected timestamps.

A :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
``refill_rate`` tokens per second.  The limiter never reads a clock itself:
every call receives ``now``, a monotonic float timestamp in seconds (for
example from :func:`time.monotonic`), so behaviour is fully reproducible in
tests.  Timestamps must never go backwards; doing so raises
:class:`TokenBucketError`, as does any non-finite or out-of-range argument.

:meth:`TokenBucket.acquire` returns a :class:`Decision` describing whether the
request was allowed, how many tokens remain, and how long the caller must wait
before the same request could succeed.  A tiny tolerance absorbs float
rounding so that retrying exactly ``retry_after`` seconds later succeeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_EPSILON = 1e-9


class TokenBucketError(ValueError):
    """Raised for invalid bucket configuration, requests or timestamps."""


@dataclass(frozen=True)
class Decision:
    """Outcome of a single :meth:`TokenBucket.acquire` call."""

    allowed: bool
    remaining: float
    retry_after: float


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenBucketError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise TokenBucketError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> float:
    result = _finite(name, value)
    if result <= 0:
        raise TokenBucketError(f"{name} must be positive, got {value!r}")
    return result


class TokenBucket:
    """A token bucket whose clock is supplied by the caller on every call."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        *,
        start_time: float,
        initial_tokens: float | None = None,
    ) -> None:
        self._capacity = _positive("capacity", capacity)
        self._refill_rate = _positive("refill_rate", refill_rate)
        self._last_time = _finite("start_time", start_time)
        if initial_tokens is None:
            self._tokens = self._capacity
        else:
            tokens = _finite("initial_tokens", initial_tokens)
            if not 0 <= tokens <= self._capacity:
                raise TokenBucketError(
                    f"initial_tokens must be within [0, {self._capacity}], "
                    f"got {initial_tokens!r}"
                )
            self._tokens = tokens

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def refill_rate(self) -> float:
        return self._refill_rate

    @property
    def last_time(self) -> float:
        """The latest timestamp the bucket has observed."""
        return self._last_time

    def available(self, now: float) -> float:
        """Return the tokens available at ``now`` after refilling."""
        self._advance(now)
        return self._tokens

    def acquire(self, now: float, tokens: float = 1.0) -> Decision:
        """Try to take ``tokens`` at ``now``; consume them only if allowed."""
        requested = self._validate_request(tokens)
        self._advance(now)
        if self._tokens + _EPSILON >= requested:
            self._tokens = max(0.0, self._tokens - requested)
            return Decision(allowed=True, remaining=self._tokens, retry_after=0.0)
        retry_after = (requested - self._tokens) / self._refill_rate
        return Decision(allowed=False, remaining=self._tokens, retry_after=retry_after)

    def time_until_available(self, now: float, tokens: float = 1.0) -> float:
        """Return seconds from ``now`` until ``tokens`` could be acquired."""
        requested = self._validate_request(tokens)
        self._advance(now)
        if self._tokens + _EPSILON >= requested:
            return 0.0
        return (requested - self._tokens) / self._refill_rate

    def _validate_request(self, tokens: float) -> float:
        requested = _positive("tokens", tokens)
        if requested > self._capacity:
            raise TokenBucketError(
                f"tokens must not exceed capacity {self._capacity}, got {tokens!r}"
            )
        return requested

    def _advance(self, now: float) -> None:
        timestamp = _finite("now", now)
        if timestamp < self._last_time:
            raise TokenBucketError(
                f"timestamp {timestamp!r} is earlier than last seen {self._last_time!r}"
            )
        elapsed = timestamp - self._last_time
        self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_rate)
        self._last_time = timestamp
