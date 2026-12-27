"""Parse HTTP ``Cache-Control`` headers and decide how a cache may use a response.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for ``stale-while-revalidate`` and ``immutable``.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header into a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted arguments may contain commas, unknown directives
are ignored and only the first occurrence of a repeated directive counts.
Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; a negative,
fractional, empty or otherwise malformed value is never raised as an error --
the directive's value stays ``None`` and its name is listed in
:attr:`CacheControl.invalid`.  Values beyond 2**31 are capped at
:data:`MAX_DELTA_SECONDS` (RFC 9111 section 1.2.2).  Qualified ``no-cache``
and ``private`` forms (``private="Set-Cookie"``) are treated as unqualified,
which is the more restrictive reading.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  Times are numbers of seconds (for example Unix
timestamps), so results are deterministic.  A response whose applicable
``max-age``/``s-maxage`` is malformed gets a lifetime of zero, i.e. it is
stale, as section 4.2.1 encourages.  No heuristic freshness is applied.

:func:`evaluate_cache` combines both into a :class:`CacheDecision` whose
action is checked in this order:

``bypass``
    The response or request carries ``no-store``, or the response is
    ``private`` and the cache is shared.  Nothing may be stored or served.
``revalidate``
    The response or request carries ``no-cache``.
``store_fresh``
    The stored response is fresh (age below its freshness lifetime) and
    satisfies any request ``max-age``.  A fresh ``immutable`` response
    ignores request ``max-age`` (a normal reload) but not request
    ``no-cache`` (a forced reload).
``serve_stale``
    The response is stale but still inside its ``stale-while-revalidate``
    window: serve it while revalidating in the background.
``revalidate``
    Anything else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives recognised in one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in header:
        if escaped:
            escaped = False
        elif in_quotes and ch == "\\":
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(raw: str | None) -> int | None:
    """Return the delta-seconds in ``raw``, or ``None`` when it is malformed."""
    if raw is None:
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    values: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, _, argument = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(argument if "=" in directive else None)
            if seconds is None:
                invalid.append(name)
            else:
                values[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, invalid=tuple(invalid))


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both prefer
    ``max-age`` over ``expires - date``.  A malformed directive that would
    otherwise apply makes the lifetime zero.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | int | None = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    ``request_time`` and ``date`` default to ``response_time``.  ``age`` is
    the ``Age`` header value; a malformed one is ignored.
    """
    request_time = response_time if request_time is None else request_time
    date = response_time if date is None else date
    age_value = _parse_delta_seconds(str(age)) if age is not None else None
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def evaluate_cache(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age: str | int | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache may use a stored response."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(
        response,
        shared=shared,
        date=response_time if date is None else date,
        expires=expires,
    )
    age_now = current_age(
        now=now,
        response_time=response_time,
        request_time=request_time,
        date=date,
        age=age,
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age_now, reason)

    if response.no_store:
        return decide(BYPASS, "response no-store")
    if request.no_store:
        return decide(BYPASS, "request no-store")
    if shared and response.private:
        return decide(BYPASS, "private response in shared cache")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache")
    if age_now < lifetime:
        if (
            request.max_age is not None
            and age_now > request.max_age
            and not response.immutable
        ):
            return decide(REVALIDATE, "older than request max-age")
        return decide(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age_now < lifetime + swr:
        return decide(SERVE_STALE, "within stale-while-revalidate")
    return decide(REVALIDATE, "stale")
