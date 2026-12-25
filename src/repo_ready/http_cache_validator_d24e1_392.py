"""Parse ``Cache-Control`` headers and decide what a cache should do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` field value into a :class:`CacheControl`.
Directive names are case-insensitive; values may be tokens or quoted
strings, and commas inside quoted strings do not split directives.  The
recognised directives are ``max-age``, ``s-maxage``,
``stale-while-revalidate`` (delta-seconds) and ``no-cache``, ``no-store``,
``immutable``, ``private``, ``public`` (flags; a field-name list such as
``no-cache="Set-Cookie"`` still sets the flag).  Unknown directives are
ignored.

A delta-seconds value must be a non-negative integer (``max-age=60`` or
``max-age="60"``).  A missing, negative, fractional or otherwise non-digit
value is not an error: the directive is left unset and its name is recorded
in :attr:`CacheControl.invalid`.  Values above :data:`MAX_DELTA_SECONDS`
are capped to it (RFC 9111 section 1.2.2).  When a directive repeats, the
first occurrence wins.

:func:`freshness_lifetime` follows RFC 9111 section 4.2.1: a shared cache
uses ``s-maxage`` over ``max-age``, a private cache ignores ``s-maxage``,
and ``Expires - Date`` is the fallback.  :func:`current_age` follows
section 4.2.3.  :func:`decide` combines both into one :class:`CacheAction`,
checking these rules in order:

1. ``no-store`` on the request or response: ``bypass``.
2. A shared cache and a ``private`` response: ``bypass``.
3. A malformed ``max-age``/``s-maxage`` on the response (the response is
   treated as stale, per section 4.2.1) or ``no-cache`` on the response:
   ``revalidate``.
4. A fresh ``immutable`` response: ``store_fresh``, even when the request
   asks to revalidate (RFC 8246).
5. ``no-cache`` on the request, or a request ``max-age`` the current age
   exceeds: ``revalidate``.
6. A fresh response (lifetime greater than current age): ``store_fresh``.
7. A stale response still inside its ``stale-while-revalidate`` window:
   ``serve_stale``.
8. Otherwise: ``revalidate``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MAX_DELTA_SECONDS",
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

#: Largest delta-seconds value kept; larger values are capped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS_RE = re.compile(r"[0-9]+")
#: One directive: a name, then optionally ``=`` and a token or quoted string.
_DIRECTIVE_RE = re.compile(
    r"""\s*([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,"]*))?\s*(?:,|$)"""
)


class CacheAction(str, Enum):
    """What a cache should do with a stored response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    #: Names of delta-seconds directives whose value was malformed.
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The outcome of :func:`decide`."""

    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | int | None) -> int | None:
    """Return a delta-seconds value as an int, or ``None`` when malformed."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, MAX_DELTA_SECONDS) if value >= 0 else None
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on bad input."""
    seen: dict[str, str | None] = {}
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group(1).lower()
        if name not in seen:
            seen[name] = match.group(2)

    deltas: dict[str, int | None] = {}
    invalid: list[str] = []
    for name in _DELTA_DIRECTIVES:
        if name not in seen:
            deltas[name] = None
            continue
        deltas[name] = parse_delta_seconds(seen[name])
        if deltas[name] is None:
            invalid.append(name)

    return CacheControl(
        max_age=deltas["max-age"],
        s_maxage=deltas["s-maxage"],
        stale_while_revalidate=deltas["stale-while-revalidate"],
        **{name.replace("-", "_"): name in seen for name in _FLAG_DIRECTIVES},
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    ``expires`` and ``date`` are the ``Expires`` and ``Date`` header values
    as epoch seconds; they are used only when no max-age directive applies.
    A response without explicit freshness information gets 0.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age: str | int | None = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    ``age`` is the ``Age`` header value; a malformed one counts as 0.
    """
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response: str | CacheControl | None,
    request: str | CacheControl | None = None,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache does with a stored response.

    ``age`` is the response's current age, as from :func:`current_age`.
    """
    response_cc = _as_cache_control(response)
    request_cc = _as_cache_control(request)
    lifetime = freshness_lifetime(response_cc, shared=shared, expires=expires, date=date)
    age = max(0, age)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response_cc.no_store or request_cc.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response_cc.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if {"max-age", "s-maxage"} & set(response_cc.invalid):
        return result(CacheAction.REVALIDATE, "malformed freshness directive")
    if response_cc.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if fresh and response_cc.immutable:
        return result(CacheAction.STORE_FRESH, "fresh immutable response")
    if request_cc.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if request_cc.max_age is not None and age > request_cc.max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")
    swr = response_cc.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")


def _as_cache_control(value: str | CacheControl | None) -> CacheControl:
    return value if isinstance(value, CacheControl) else parse_cache_control(value)
