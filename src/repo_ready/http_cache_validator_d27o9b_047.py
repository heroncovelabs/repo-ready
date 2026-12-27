"""Parse HTTP ``Cache-Control`` headers and decide cache actions (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` field value (a string, an iterable of field lines,
or ``None``) into a :class:`CacheControl`.  Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
unknown directives are ignored.  The recognised directives are ``max-age``,
``s-maxage``, ``no-cache``, ``no-store``, ``stale-while-revalidate``,
``immutable``, ``private`` and ``public``.

Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) take
delta-seconds: a non-negative integer, optionally quoted.  Values beyond
2**31 are clamped to :data:`MAX_DELTA_SECONDS` (RFC 9111 section 1.2.2).  A
missing, negative or non-integer value never raises; the directive is
recorded in :attr:`CacheControl.invalid` and left unset.  A response whose
applicable freshness directive is invalid is treated as stale, so it is
revalidated rather than served (RFC 9111 section 4.2.1).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide` combines them into one of the
:data:`ACTIONS`, checked in this order:

``bypass``
    Either message carries ``no-store``, or a shared cache sees a
    ``private`` response.  ``no-store`` takes precedence over every other
    directive.
``revalidate``
    The response carries ``no-cache``, its freshness directive is invalid,
    or the request carries ``no-cache`` or a ``max-age`` the current age
    exceeds.  A fresh ``immutable`` response ignores the request-side
    directives (RFC 8246).
``store_fresh``
    The response is fresh: its freshness lifetime exceeds its current age.
``serve_stale``
    The response is stale by no more than its ``stale-while-revalidate``
    window (RFC 5861), so it may be served while revalidating in the
    background.
``revalidate``
    Any other stale response.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Possible results of :func:`decide`.
ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: Largest delta-seconds value kept; larger values are clamped to it.
MAX_DELTA_SECONDS = 2147483648

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")
#: One directive: a token name, then an optional token or quoted-string value.
_DIRECTIVE = re.compile(r'\s*([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,"]*))?\s*(?:,|$)')


@dataclass(frozen=True)
class CacheControl:
    """Directives read from one ``Cache-Control`` header."""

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


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on bad input."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    position = 0
    while position < len(header):
        match = _DIRECTIVE.match(header, position)
        if match is None or match.end() == position:
            # Skip an unparseable fragment up to the next comma.
            comma = header.find(",", position)
            position = len(header) if comma < 0 else comma + 1
            continue
        position = match.end()
        name, value = match.group(1).lower(), match.group(2)
        if name in _AGE_DIRECTIVES:
            if name in ages or name in invalid:
                continue
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def _freshness_invalid(response: CacheControl, *, shared: bool) -> bool:
    """Whether the directive that would set the lifetime is malformed."""
    if shared and response.s_maxage is not None:
        return False
    if shared and "s-maxage" in response.invalid:
        return True
    return response.max_age is None and "max-age" in response.invalid


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage``; then ``max-age`` applies, then
    ``expires - date`` when both are given (as epoch seconds).  An invalid
    applicable directive, or no information at all, gives 0.
    """
    if _freshness_invalid(response, shared=shared):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  ``request_time`` defaults to ``response_time``
    and ``date`` to ``response_time``.  A malformed ``Age`` header is
    ignored (RFC 9111 section 5.1); only its first list member is used.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = 0
    if age_header is not None:
        age_value = parse_delta_seconds(age_header.split(",")[0]) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide what to do with a stored ``response`` of current ``age``."""
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result("bypass", "no-store")
    if shared and response.private:
        return result("bypass", "private response in shared cache")
    if response.no_cache:
        return result("revalidate", "response no-cache")
    if _freshness_invalid(response, shared=shared):
        return result("revalidate", "malformed freshness directive")
    fresh = lifetime > age
    if not (fresh and response.immutable):
        if request.no_cache:
            return result("revalidate", "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return result("revalidate", "older than request max-age")
    if fresh:
        return result("store_fresh", "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result("serve_stale", "within stale-while-revalidate")
    return result("revalidate", "stale")
