"""Parse ``Cache-Control`` headers and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 (with ``stale-while-revalidate`` from
RFC 5861 and ``immutable`` from RFC 8246).  :func:`parse_cache_control` reads a
request or response header, :func:`freshness_lifetime` and :func:`current_age`
do the age arithmetic, and :func:`decide` picks one of :data:`ACTIONS`:

``bypass``
    Do not store or reuse: ``no-store`` on either side, or, for a shared cache,
    a ``private`` response or an authorized request whose response lacks
    ``public``, ``s-maxage`` and ``must-revalidate``.  This takes precedence
    over every other rule.
``store_fresh``
    The response may be stored and is fresh.
``serve_stale``
    The response is stale but inside its ``stale-while-revalidate`` window:
    serve it and revalidate in the background.
``revalidate``
    The response may be stored but must be validated before reuse.

The clock is never read: callers pass every timestamp as seconds since the Unix
epoch.  Heuristic freshness is not applied.

Malformed delta-seconds (negative, fractional, empty or non-numeric) never
raise.  The value is rejected and the directive name is listed in
:attr:`CacheControl.invalid`.  A response whose governing lifetime directive is
malformed is treated as stale (RFC 9111 section 4.2.1); a malformed request
``max-age``, ``stale-while-revalidate`` or ``Age`` header is ignored.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

# RFC 9111 section 1.2.2: larger delta-seconds are read as this value.
MAX_DELTA_SECONDS = 2_147_483_648

_SECONDS_DIRECTIVES = {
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
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}
# A list member: commas inside a closed quoted string do not split it, while a
# stray quote is an ordinary character so it cannot hide later directives.
_MEMBER = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS = re.compile(r"[0-9]+")

HeaderValue = str | Iterable[str]
Headers = Mapping[str, HeaderValue]


@dataclass(frozen=True)
class CacheControl:
    """The recognised directives of one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The outcome of :func:`decide`; ages and lifetimes are in seconds."""

    action: str
    freshness_lifetime: float
    current_age: float
    reason: str


def _join(value: object) -> str:
    """Combine a header value, or repeated field lines, into one string."""
    if isinstance(value, str):
        return value
    if isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        lines = list(value)
        if all(isinstance(line, str) for line in lines):
            return ", ".join(lines)
    raise TypeError("header values must be str or an iterable of str")


def _header(headers: Headers | None, name: str) -> str | None:
    """Look up ``name`` case-insensitively, combining repeated fields."""
    if headers is None:
        return None
    if not isinstance(headers, Mapping):
        raise TypeError("headers must be a mapping or None")
    found = [
        _join(value)
        for key, value in headers.items()
        if isinstance(key, str) and key.lower() == name
    ]
    return ", ".join(found) if found else None


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as delta-seconds, or ``None`` when malformed."""
    if not _DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: HeaderValue | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header.

    Names are case-insensitive, values may be quoted, unknown directives are
    ignored and the first occurrence of a repeated directive wins.  The field
    name list of ``no-cache="..."`` or ``private="..."`` is not interpreted:
    the directive applies to the whole response.

    Raises :class:`TypeError` if ``header`` is not ``None``, a string or an
    iterable of strings.
    """
    if header is None:
        return CacheControl()
    values: dict[str, int | bool | None] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for member in _MEMBER.findall(_join(header)):
        name, _, argument = member.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
        elif name in _SECONDS_DIRECTIVES:
            argument = argument.strip()
            if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                argument = argument[1:-1]
            seconds = _delta_seconds(argument)
            if seconds is None:
                invalid.append(name)
            values[_SECONDS_DIRECTIVES[name]] = seconds
    return CacheControl(invalid=tuple(invalid), **values)


def _timestamp(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _http_date(text: str | None) -> float | None:
    """Return an HTTP date as epoch seconds, or ``None`` when unusable."""
    if text is None:
        return None
    try:
        parsed = parsedate_to_datetime(text.strip())
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def freshness_lifetime(
    response_headers: Headers,
    *,
    shared: bool,
    response_time: float | None = None,
) -> float:
    """Return how many seconds a response stays fresh.

    The first one present governs: ``s-maxage`` (shared caches only),
    ``max-age``, then ``Expires`` minus ``Date``.  ``response_time`` stands in
    for a missing or unreadable ``Date``.  The result is 0 when there is no
    freshness information or the governing value is malformed.
    """
    if response_time is not None:
        _timestamp(response_time, "response_time")
    control = parse_cache_control(_header(response_headers, "cache-control"))
    if shared and (control.s_maxage is not None or "s-maxage" in control.invalid):
        return control.s_maxage or 0
    if control.max_age is not None or "max-age" in control.invalid:
        return control.max_age or 0
    expires = _http_date(_header(response_headers, "expires"))
    date = _http_date(_header(response_headers, "date"))
    if date is None:
        date = response_time
    if expires is None or date is None:
        return 0
    return max(0, expires - date)


def current_age(
    response_headers: Headers,
    *,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the age of a response at ``now`` (RFC 9111 section 4.2.3).

    ``request_time`` and ``response_time`` are when the cache sent the request
    and received the response.  Negative intervals caused by clock skew count
    as 0.  Only the first member of the ``Age`` header is used.
    """
    _timestamp(request_time, "request_time")
    _timestamp(response_time, "response_time")
    _timestamp(now, "now")
    age_header = _header(response_headers, "age")
    age_value = 0
    if age_header is not None:
        age_value = _delta_seconds(age_header.split(",")[0].strip()) or 0
    date = _http_date(_header(response_headers, "date"))
    apparent_age = 0 if date is None else max(0, response_time - date)
    corrected_age = age_value + max(0, response_time - request_time)
    return max(apparent_age, corrected_age) + max(0, now - response_time)


def decide(
    response_headers: Headers,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    request_headers: Headers | None = None,
) -> CacheDecision:
    """Choose the cache action for a response; see the module docstring.

    A request ``no-cache`` forces revalidation.  A request ``max-age`` rejects
    older responses and any stale one, except that ``max-age=0`` (a reload)
    does not revalidate a fresh ``immutable`` response.  A stale response is
    never served when it carries ``must-revalidate``, or, in a shared cache,
    ``proxy-revalidate`` or ``s-maxage``.
    """
    response = parse_cache_control(_header(response_headers, "cache-control"))
    request = parse_cache_control(_header(request_headers, "cache-control"))
    lifetime = freshness_lifetime(
        response_headers, shared=shared, response_time=response_time
    )
    age = current_age(
        response_headers,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store:
        return result("bypass", "request no-store")
    if response.no_store:
        return result("bypass", "response no-store")
    if shared and response.private:
        return result("bypass", "private response in a shared cache")
    if (
        shared
        and _header(request_headers, "authorization") is not None
        and not (
            response.public
            or response.must_revalidate
            or response.s_maxage is not None
        )
    ):
        return result("bypass", "authorized request in a shared cache")
    if response.no_cache:
        return result("revalidate", "response no-cache")
    if request.no_cache:
        return result("revalidate", "request no-cache")

    fresh = age < lifetime
    if request.max_age is not None:
        reload_of_immutable = request.max_age == 0 and response.immutable and fresh
        if age > request.max_age and not reload_of_immutable:
            return result("revalidate", "older than request max-age")
    if fresh:
        return result("store_fresh", "response is fresh")

    must_not_serve_stale = response.must_revalidate or (
        shared
        and (
            response.proxy_revalidate
            or response.s_maxage is not None
            or "s-maxage" in response.invalid
        )
    )
    window = response.stale_while_revalidate
    if (
        window is not None
        and request.max_age is None
        and not must_not_serve_stale
        and age < lifetime + window
    ):
        return result("serve_stale", "within stale-while-revalidate window")
    return result("revalidate", "response is stale")
