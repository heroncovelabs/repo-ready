"""Parse HTTP ``Cache-Control`` headers and decide cache actions (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` header into a :class:`CacheControl`.  Directive
names are matched case-insensitively, values may be quoted, and commas inside
quoted strings do not split directives.  Recognised directives are
``max-age``, ``s-maxage``, ``stale-while-revalidate``, ``no-cache``,
``no-store``, ``immutable``, ``private``, ``public``, ``must-revalidate`` and
``proxy-revalidate``; anything else is ignored.  When a directive repeats,
the first occurrence wins.  Qualified forms such as ``private="Set-Cookie"``
are treated as their unqualified, more restrictive form.

Age directives take delta-seconds: a non-negative integer, optionally
quoted.  A missing, negative or non-integer value is never an error; the
directive is left unset and its name is recorded in
:attr:`CacheControl.invalid`.  Values above :data:`MAX_DELTA_SECONDS` are
clamped to it (RFC 9111 section 1.2.2).

:func:`current_age` implements the age calculation of RFC 9111 section
4.2.3 and :func:`freshness_lifetime` the lifetime of section 4.2.1.
:func:`decide_cache_action` combines both into one of four
:class:`CacheAction` values, checked in this order:

``bypass``
    ``no-store`` on the request or response, or ``private`` on a response
    held by a shared cache.  ``no-store`` takes precedence over everything.
``revalidate``
    ``no-cache`` on the response, or on the request unless the response is
    fresh and ``immutable``; a response whose age exceeds the request's
    ``max-age``; or a stale response that may not be served stale.
``store_fresh``
    The response is fresh: its age is below its freshness lifetime.
``serve_stale``
    The response is stale by no more than its ``stale-while-revalidate``
    window and neither ``must-revalidate`` nor, for shared caches,
    ``proxy-revalidate`` forbids it.  The caller serves it and revalidates
    in the background.

A response with an invalid freshness directive (``max-age``, or
``s-maxage`` for shared caches) has a freshness lifetime of zero, so it is
treated as stale, as RFC 9111 section 4.2.1 encourages.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31
"""Largest delta-seconds value kept; larger values are clamped to it."""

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
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}


class CacheAction(str, Enum):
    """What a cache should do with a stored response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; unset age directives are ``None``."""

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
    """The chosen action together with the figures it was based on."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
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


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed.

    Only ASCII digits are accepted (after removing surrounding quotes and
    whitespace), so negative numbers, decimals and signs are rejected.
    """
    if value is None:
        return None
    text = _unquote(value.strip()).strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    values: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if has_value else None
            if seconds is None:
                invalid.append(name)
            else:
                values[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, invalid=tuple(invalid))


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  ``date_value`` is the response's
    ``Date`` and ``age_value`` its ``Age`` header (see
    :func:`parse_delta_seconds`); either may be ``None`` when absent.
    """
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date_value: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; both caches then
    fall back to ``Expires`` minus ``Date``.  An invalid freshness directive
    or the absence of any freshness information yields ``0``.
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
    if expires is not None and date_value is not None:
        return max(0, int(expires - date_value))
    return 0


def decide_cache_action(
    response_cache_control: str | None,
    age: int,
    *,
    request_cache_control: str | None = None,
    shared: bool = False,
    date_value: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide what a cache does with a stored response of the given ``age``."""
    response = parse_cache_control(response_cache_control)
    request = parse_cache_control(request_cache_control)
    lifetime = freshness_lifetime(response, shared=shared, date_value=date_value, expires=expires)

    def decision(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return decision(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return decision(CacheAction.BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decision(CacheAction.REVALIDATE, "response no-cache")
    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return decision(CacheAction.REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return decision(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return decision(CacheAction.STORE_FRESH, "fresh")
    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate
    if not must_revalidate and window is not None and age - lifetime <= window:
        return decision(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return decision(CacheAction.REVALIDATE, "stale")
