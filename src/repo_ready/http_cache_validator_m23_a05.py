"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` header -- a string, several field lines, or
``None`` -- into a :class:`CacheControl`.  Directive names are matched
case-insensitively; commas inside quoted arguments (``private="a, b"``) do
not split directives.  The recognised directives are ``max-age``,
``s-maxage``, ``stale-while-revalidate`` (RFC 5861), ``no-cache``,
``no-store``, ``immutable`` (RFC 8246), ``private`` and ``public``; anything
else is ignored.

Age directives take delta-seconds: a non-negative integer, optionally quoted.
A negative, fractional, empty or non-numeric value is never raised as an
error: the directive's value stays ``None`` and its name is listed in
:attr:`CacheControl.invalid`.  An invalid ``max-age`` or ``s-maxage`` that
would govern freshness makes the response stale (RFC 9111 section 4.2.1).
Values above :data:`MAX_DELTA_SECONDS` are clamped to it (section 1.2.2).
When a directive repeats, its first occurrence wins.

:func:`freshness_lifetime` follows section 4.2.1 (``s-maxage`` for shared
caches, then ``max-age``, then ``Expires`` minus ``Date``; no heuristic
freshness), :func:`current_age` follows section 4.2.3, and :func:`decide`
combines them into one :class:`CacheAction`:

``bypass``
    The response must not be stored or served from cache: ``no-store`` on
    the request or response, or ``private`` seen by a shared cache.
``revalidate``
    The cache must check with the origin first: response or request
    ``no-cache``, a request ``max-age`` the current age exceeds, or a stale
    response past its ``stale-while-revalidate`` window.
``serve_stale``
    The response is stale but within ``stale-while-revalidate``: serve it
    and revalidate in the background.
``store_fresh``
    The response is fresh and may be stored and served as is.  A fresh
    ``immutable`` response ignores request ``no-cache`` and ``max-age``.

Rules are checked in that order, so ``no-store`` always takes precedence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

#: Largest delta-seconds value honoured; larger values are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = {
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


class CacheAction(StrEnum):
    """What a cache should do with a stored or incoming response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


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
    #: Names of age directives whose value was malformed, in header order.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen by :func:`decide`, with the numbers behind it."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    quoted = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return delta-seconds as an int, or ``None`` when malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` field lines into a :class:`CacheControl`."""
    if header is None:
        return CacheControl()
    text = header if isinstance(header, str) else ",".join(header)
    values: dict[str, int | bool] = {}
    invalid: list[str] = []
    for directive in _split_directives(text):
        name, has_argument, argument = directive.partition("=")
        name = name.strip().lower()
        if name in _AGE_DIRECTIVES:
            field = _AGE_DIRECTIVES[name]
            if field in values or name in invalid:
                continue
            seconds = _parse_delta_seconds(argument if has_argument else None)
            if seconds is None:
                invalid.append(name)
            else:
                values[field] = seconds
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, invalid=tuple(invalid))


def parse_age(value: str | int | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when absent or malformed."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    return _parse_delta_seconds(value)


def _coerce(header: CacheControl | str | Iterable[str] | None) -> CacheControl:
    return header if isinstance(header, CacheControl) else parse_cache_control(header)


def freshness_lifetime(
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``expires`` and ``date`` are the parsed ``Expires`` and ``Date`` headers
    as epoch seconds.  A malformed governing age directive yields ``0``.
    """
    cc = _coerce(response)
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.invalid:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    if "max-age" in cc.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    now: int,
    request_time: int,
    response_time: int,
    date: int | None = None,
    age: str | int | None = None,
) -> int:
    """Return the response's current age in seconds (RFC 9111 section 4.2.3).

    Times are epoch seconds; ``age`` is the raw ``Age`` header, ignored when
    malformed.
    """
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (parse_age(age) or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl | str | Iterable[str] | None,
    *,
    shared: bool,
    current_age: int,
    request: CacheControl | str | Iterable[str] | None = None,
    expires: int | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Choose the :class:`CacheAction` for a response of age ``current_age``."""
    response_cc = _coerce(response)
    request_cc = _coerce(request)
    lifetime = freshness_lifetime(response_cc, shared=shared, expires=expires, date=date)
    fresh = current_age < lifetime

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, current_age, reason)

    if response_cc.no_store or request_cc.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response_cc.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if response_cc.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")
    if not (fresh and response_cc.immutable):
        if request_cc.no_cache:
            return result(CacheAction.REVALIDATE, "request no-cache")
        if request_cc.max_age is not None and current_age > request_cc.max_age:
            return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")
    window = response_cc.stale_while_revalidate
    if window is not None and current_age < lifetime + window:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
