"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
quoted arguments (``private="Set-Cookie"``) are understood, and the first
occurrence of a repeated directive wins.  Delta-seconds arguments must be
plain non-negative integers (RFC 9111 section 1.2.2); anything else, such as
``max-age=-1`` or ``max-age=1.5``, is recorded in ``CacheControl.malformed``
instead of raising, and the directive value is left unset.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3.  ``decide`` folds both headers into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache;
- ``store_fresh``: the response is fresh and may be served as is;
- ``serve_stale``: the response is stale but still within its
  ``stale-while-revalidate`` window;
- ``revalidate``: the response must be validated with the origin first.

A response whose freshness directives are malformed is treated as stale, as
RFC 9111 section 4.2.1 encourages.  No heuristic freshness is applied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2**31.
_DELTA_SECONDS_CAP = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``malformed`` in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide` with the numbers and reasons behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds in ``value``, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _DELTA_SECONDS_CAP)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    if header is None:
        return CacheControl()
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in malformed:
                continue
            seconds = parse_delta_seconds(raw_value) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def _check_time(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    A shared cache prefers ``s-maxage`` over ``max-age``; both take
    precedence over ``expires - date`` (epoch seconds).  Malformed freshness
    directives make the response stale (lifetime ``0``).
    """
    relevant = {"max-age", "s-maxage"} if shared else {"max-age"}
    if relevant.intersection(response.malformed):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        lifetime = _check_time(expires, "expires") - _check_time(date, "date")
        return max(0, int(lifetime))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3.

    Times are epoch seconds.  A missing or malformed ``Age`` header counts as
    zero; a missing ``date`` falls back to ``response_time``.
    """
    request_time = _check_time(request_time, "request_time")
    response_time = _check_time(response_time, "response_time")
    now = _check_time(now, "now")
    date_value = response_time if date is None else _check_time(date, "date")
    age_value = parse_delta_seconds(age_header) or 0

    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    age: int,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored response that is ``age`` seconds old.

    A fresh ``immutable`` response is served without honouring request
    ``no-cache`` or ``max-age`` (RFC 8246 reload semantics).
    """
    if isinstance(age, bool) or not isinstance(age, int) or age < 0:
        raise ValueError("age must be a non-negative integer")
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(
        response, shared=shared, date=date, expires=expires
    )
    reasons = [f"malformed request directive: {name}" for name in request.malformed]
    reasons += [f"malformed response directive: {name}" for name in response.malformed]

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")
    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
