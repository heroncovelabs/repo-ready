"""Parse HTTP ``Retry-After`` headers into bounded backoff delays.

The header carries either a non-negative integer number of seconds
(delta-seconds) or an HTTP-date.  ``parse_retry_after`` returns the delay in
seconds, clamped to ``[min_delay, max_delay]``.  The current time is passed in
explicitly so results are deterministic.  Used by the Graded bridge when
polling a public repo or a private repo.  Only the standard library is used.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "DEFAULT_MAX_DELAY",
    "DEFAULT_MIN_DELAY",
    "RetryAfterError",
    "clamp_delay",
    "parse_retry_after",
]

DEFAULT_MIN_DELAY = 0.0
DEFAULT_MAX_DELAY = 300.0

_DELTA_RE = re.compile(r"[0-9]+")


class RetryAfterError(ValueError):
    """Raised when a Retry-After value or its bounds are invalid."""


def _check_bounds(min_delay: float, max_delay: float) -> None:
    for value in (min_delay, max_delay):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RetryAfterError("bounds must be numbers")
        if value != value or value in (float("inf"), float("-inf")):
            raise RetryAfterError("bounds must be finite")
    if min_delay < 0:
        raise RetryAfterError("min_delay must be non-negative")
    if max_delay < min_delay:
        raise RetryAfterError("max_delay must be at least min_delay")


def clamp_delay(
    seconds: float,
    min_delay: float = DEFAULT_MIN_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
) -> float:
    """Clamp ``seconds`` into ``[min_delay, max_delay]``."""
    _check_bounds(min_delay, max_delay)
    return float(min(max(seconds, min_delay), max_delay))


def parse_retry_after(
    value: str | None,
    now: datetime,
    min_delay: float = DEFAULT_MIN_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
) -> float | None:
    """Return the bounded delay in seconds, or ``None`` if unusable.

    ``None``, blank, or malformed values yield ``None``.  Dates in the past
    yield ``min_delay``.  ``now`` must be timezone-aware.  Invalid bounds or a
    naive ``now`` raise :class:`RetryAfterError`.
    """
    _check_bounds(min_delay, max_delay)
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise RetryAfterError("now must be a timezone-aware datetime")
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if _DELTA_RE.fullmatch(text):
        return clamp_delay(float(int(text)), min_delay, max_delay)
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return clamp_delay((when - now).total_seconds(), min_delay, max_delay)
