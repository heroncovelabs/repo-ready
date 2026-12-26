"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Pure standard library.  :func:`parse_cache_control` turns one or more
``Cache-Control`` field values into a :class:`CacheControl`.  Directive names
are matched case-insensitively and values may be tokens or quoted strings.
The recognised directives are ``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``no-cache``, ``no-store``, ``must-revalidate``,
``proxy-revalidate``, ``immutable``, ``private`` and ``public``; anything else
is ignored.  When a directive repeats, the first occurrence wins (RFC 9111
section 4.2.1).  The field-name forms ``no-cache="..."`` and ``private="..."``
are treated as their unqualified, more restrictive forms.

A delta-seconds directive whose value is missing, negative or not an integer
is never raised as an error: it is left unset and its name is recorded in
:attr:`CacheControl.invalid`.  Following RFC 9111 section 4.2.1, a response
with invalid freshness information is treated as stale.  Values beyond
``2**31`` are clamped to ``2**31`` (section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3, and :func:`decide` combines them into one of four actions:

``bypass``
    The response must not be stored or reused: ``no-store`` on the request
    or response, or ``private`` in a shared cache.
``revalidate``
    The stored response must be validated with the origin first.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while revalidating in the background.
``store_fresh``
    The response is fresh and may be stored and served as is.

Times are seconds since the epoch; ages and lifetimes are whole seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

DELTA_SECONDS_MAX = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), DELTA_SECONDS_MAX)


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            result.append(char)
            escaped = False
        return "".join(result)
    return value


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one Cache-Control field value, or several field lines, into directives."""
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        header = ",".join(header)

    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if sep else None
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=tuple(invalid), **fields)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both prefer
    ``max-age`` over ``Expires - Date``.  Invalid applicable directives make
    the lifetime zero.  No heuristic freshness is applied.
    """
    applicable = ("s-maxage", "max-age") if shared else ("max-age",)
    if any(name in response.invalid for name in applicable):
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
    request_time: float,
    response_time: float,
    date: float | None = None,
    age: str | int | None = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 section 4.2.3).

    ``age`` is the ``Age`` header value; a malformed one is ignored.
    """
    age_value = parse_delta_seconds(str(age)) if age is not None else None
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return min(int(corrected_initial_age + resident_time), DELTA_SECONDS_MAX)


def decide(
    response: CacheControl,
    *,
    age: int,
    request: CacheControl | None = None,
    shared: bool = False,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose the cache action for a response of the given current ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if "max-age" in request.invalid:
        return result(REVALIDATE, "invalid request max-age")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if age < lifetime:
        return result(STORE_FRESH, "fresh")

    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    if must_revalidate:
        return result(REVALIDATE, "stale and must revalidate")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
