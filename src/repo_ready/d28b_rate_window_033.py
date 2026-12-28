"""Deterministic token-bucket and fixed-window rate limiter state evaluators.

Pure standard library.  Neither evaluator reads the clock: the caller injects
``now`` (and the stored state), so every result is reproducible.

- :func:`evaluate_token_bucket` refills a bucket at ``refill_rate`` tokens per
  second (capped at ``capacity``), then decides whether ``requested`` tokens
  can be taken.  A denied request takes nothing and reports ``retry_after``,
  the seconds until enough tokens will have accumulated.
- :func:`evaluate_fixed_window` counts requests in aligned windows of
  ``window_seconds``.  Once ``now`` reaches the end of the stored window, the
  window is advanced to the latest aligned start and its count reset.  A
  denied request is not counted and reports ``retry_after`` until the window
  ends.

Inputs are validated strictly: integers must be real ``int`` values (not
``bool``), real numbers must be finite ``int`` or ``float`` values, and
out-of-range values raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "FixedWindowState",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
]


@dataclass(frozen=True)
class TokenBucketState:
    """Outcome of one token-bucket evaluation.

    ``tokens`` is the level after the decision; ``timestamp`` is ``now``.
    """

    allowed: bool
    tokens: float
    retry_after: float
    timestamp: float


@dataclass(frozen=True)
class FixedWindowState:
    """Outcome of one fixed-window evaluation.

    ``count`` is the number counted in the (possibly advanced) window after
    the decision; ``window_start`` and ``window_end`` bound that window.
    """

    allowed: bool
    count: int
    remaining: int
    window_start: float
    window_end: float
    retry_after: float


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_real(
    name: str, value: object, *, minimum: float | None = None, positive: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return number


def evaluate_token_bucket(
    *,
    capacity: int,
    refill_rate: float,
    tokens: float,
    last_timestamp: float,
    now: float,
    requested: int = 1,
) -> TokenBucketState:
    """Refill a token bucket up to ``now`` and decide on ``requested`` tokens.

    Arguments:
        capacity: maximum tokens the bucket holds; integer ``>= 1``.
        refill_rate: tokens added per second; finite and ``> 0``.
        tokens: stored level at ``last_timestamp``; finite, ``0 <= tokens <= capacity``.
        last_timestamp: when ``tokens`` was stored; finite.
        now: evaluation time; finite and ``>= last_timestamp``.
        requested: tokens the request needs; integer with ``1 <= requested <= capacity``.

    Returns a :class:`TokenBucketState`.  When allowed, ``tokens`` is the
    level left after taking ``requested`` and ``retry_after`` is ``0.0``.
    When denied, nothing is taken, ``tokens`` is the refilled level, and
    ``retry_after`` is the seconds until ``requested`` tokens are available.

    Raises :class:`ValueError` for any invalid argument.
    """
    cap = _check_int("capacity", capacity, 1)
    rate = _check_real("refill_rate", refill_rate, positive=True)
    level = _check_real("tokens", tokens, minimum=0.0)
    if level > cap:
        raise ValueError(f"tokens must be <= capacity {cap}, got {tokens!r}")
    last = _check_real("last_timestamp", last_timestamp)
    current = _check_real("now", now)
    if current < last:
        raise ValueError(f"now ({now!r}) must be >= last_timestamp ({last_timestamp!r})")
    need = _check_int("requested", requested, 1)
    if need > cap:
        raise ValueError(f"requested must be <= capacity {cap}, got {requested!r}")

    available = min(float(cap), level + (current - last) * rate)
    if available >= need:
        return TokenBucketState(
            allowed=True, tokens=available - need, retry_after=0.0, timestamp=current
        )
    return TokenBucketState(
        allowed=False,
        tokens=available,
        retry_after=(need - available) / rate,
        timestamp=current,
    )


def evaluate_fixed_window(
    *,
    limit: int,
    window_seconds: float,
    window_start: float,
    count: int,
    now: float,
    requested: int = 1,
) -> FixedWindowState:
    """Count ``requested`` events against a fixed window at time ``now``.

    Arguments:
        limit: maximum events per window; integer ``>= 1``.
        window_seconds: window length; finite and ``> 0``.
        window_start: start of the stored window; finite.
        count: events already counted in that window; integer ``0 <= count <= limit``.
        now: evaluation time; finite and ``>= window_start``.
        requested: events in this request; integer ``1 <= requested <= limit``.

    If ``now`` is at or past the end of the stored window, the window moves to
    the aligned start ``window_start + k * window_seconds`` containing ``now``
    and the count restarts at zero.  An allowed request adds ``requested`` to
    the count.  A denied request leaves the count unchanged and reports
    ``retry_after`` as the seconds until the window ends.

    Raises :class:`ValueError` for any invalid argument.
    """
    max_count = _check_int("limit", limit, 1)
    size = _check_real("window_seconds", window_seconds, positive=True)
    start = _check_real("window_start", window_start)
    used = _check_int("count", count, 0)
    if used > max_count:
        raise ValueError(f"count must be <= limit {max_count}, got {count!r}")
    current = _check_real("now", now)
    if current < start:
        raise ValueError(f"now ({now!r}) must be >= window_start ({window_start!r})")
    need = _check_int("requested", requested, 1)
    if need > max_count:
        raise ValueError(f"requested must be <= limit {max_count}, got {requested!r}")

    steps = math.floor((current - start) / size)
    if steps > 0:
        start = start + steps * size
        used = 0
    end = start + size
    if used + need <= max_count:
        used += need
        return FixedWindowState(
            allowed=True,
            count=used,
            remaining=max_count - used,
            window_start=start,
            window_end=end,
            retry_after=0.0,
        )
    return FixedWindowState(
        allowed=False,
        count=used,
        remaining=max_count - used,
        window_start=start,
        window_end=end,
        retry_after=end - current,
    )
