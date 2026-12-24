"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header into a :class:`CacheControl`.  Directive names are matched
case-insensitively and unknown directives are ignored.  ``max-age``,
``s-maxage`` and ``stale-while-revalidate`` take delta-seconds (one or more
ASCII digits, optionally quoted); a missing, negative or non-integer value
is rejected -- the directive is left unset and its name is listed in
:attr:`CacheControl.malformed` -- rather than raising.  Values above
2**31 are capped at 2**31 as RFC 9111 section 1.2.2 requires.  When a
directive repeats, the first occurrence wins.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  Times are seconds on one clock (for example
epoch seconds); callers convert HTTP-dates themselves.  A malformed
``max-age`` (or, in a shared cache, ``s-maxage``) makes the response stale,
as section 4.2.1 recommends.  No heuristic freshness is applied.

:func:`decide_cache_action` combines both headers into one of four actions,
checked in this order:

``bypass``
    ``no-store`` on the request or the response, or a ``private`` response
    in a shared cache.  ``no-store`` takes precedence over every other
    directive.
``revalidate``
    The response carries ``no-cache``; the request carries ``no-cache``
    (unless the response is ``immutable`` and still fresh); the response is
    older than the request's ``max-age``; or the response is stale outside
    any ``stale-while-revalidate`` window.
``store_fresh``
    The response is fresh: its freshness lifetime exceeds its current age.
``serve_stale``
    The response is stale by less than its ``stale-while-revalidate``
    window, so it may be served while revalidating in the background.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives read from one ``Cache-Control`` header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures behind it."""

    action: str
    freshness_lifetime: int
    current_age: float
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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
    return parts


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return *value* as delta-seconds, or ``None`` if it is not valid."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header; ``None`` or ``""`` means no directives."""
    deltas: dict[str, Optional[int]] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for part in _split_directives(header or ""):
        name, has_value, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas:
                continue
            seconds = parse_delta_seconds(raw_value if has_value else None)
            deltas[name] = seconds
            if seconds is None:
                malformed.append(name)
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms (private="Set-Cookie") apply as a whole.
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


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1)."""
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    response_time: float,
    now: float,
    request_time: Optional[float] = None,
    date: Optional[float] = None,
    age_header: Optional[str] = None,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    *request_time* defaults to *response_time*, *date* (the ``Date`` header)
    to *response_time*, and a missing or malformed ``Age`` header counts as 0.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_header: Optional[str],
    request_header: Optional[str] = None,
    *,
    shared: bool,
    response_time: float,
    now: float,
    request_time: Optional[float] = None,
    date: Optional[float] = None,
    expires: Optional[float] = None,
    age_header: Optional[str] = None,
) -> CacheDecision:
    """Decide how a shared or private cache should handle a stored response."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        response_time=response_time,
        now=now,
        request_time=request_time,
        date=date,
        age_header=age_header,
    )
    fresh = lifetime > age

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response requires revalidation (no-cache)")
    if request.no_cache and not (response.immutable and fresh):
        return decision(REVALIDATE, "request requires revalidation (no-cache)")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "response is older than the request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime < window:
        return decision(SERVE_STALE, "stale within the stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
