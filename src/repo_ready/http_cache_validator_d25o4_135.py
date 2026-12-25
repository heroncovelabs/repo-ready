"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for ``stale-while-revalidate`` and ``immutable``.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
field value (or several field lines) into a :class:`CacheControl`.  Directive
names are matched case-insensitively, commas inside quoted strings do not
split directives, and the first occurrence of a repeated directive wins
(RFC 9111 section 4.2.1).  The age directives ``max-age``, ``s-maxage`` and
``stale-while-revalidate`` take delta-seconds: a non-negative integer,
optionally quoted.  A negative, fractional, empty or otherwise malformed value
is never raised as an error; the directive is left unset and its name is
recorded in :attr:`CacheControl.invalid`.  Values too large to represent are
clamped to :data:`DELTA_SECONDS_MAX` (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3, and :func:`decide_cache_action` combines them into one of
:data:`ACTIONS`:

``bypass``
    The cache must not store or serve the response: ``no-store`` in the
    request or response, or ``private`` seen by a shared cache.
``revalidate``
    The stored response must be validated with the origin first: response
    ``no-cache``, request ``no-cache`` or ``max-age`` the response does not
    satisfy, or a stale response that may not be served stale.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while revalidating in the background.
``store_fresh``
    The response is fresh and may be stored and served without contacting
    the origin.

Qualified forms such as ``private="Set-Cookie"`` or ``no-cache="Set-Cookie"``
are treated like their unqualified forms, which is the conservative reading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ACTIONS",
    "DELTA_SECONDS_MAX",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

DELTA_SECONDS_MAX = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")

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
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}

HeaderInput = Union[str, Iterable[str], None]


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, and the numbers behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def parse_delta_seconds(value: object) -> Optional[int]:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed.

    Accepts a non-negative integer or a string of digits, optionally wrapped
    in double quotes.  Booleans, negatives and fractions are rejected.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return min(value, DELTA_SECONDS_MAX) if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not _DELTA_SECONDS.fullmatch(text):
        return None
    return min(int(text), DELTA_SECONDS_MAX)


def _split_directives(field: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in field:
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


def parse_cache_control(header: HeaderInput) -> CacheControl:
    """Parse a ``Cache-Control`` field value, or several field lines."""
    if header is None:
        return CacheControl()
    fields = [header] if isinstance(header, str) else list(header)

    values: dict[str, object] = {}
    invalid: set[str] = set()
    seen: set[str] = set()
    for field in fields:
        for part in _split_directives(field):
            name, has_value, raw = part.partition("=")
            name = name.strip().lower()
            if not name or name in seen:
                continue
            seen.add(name)
            if name in _AGE_DIRECTIVES:
                seconds = parse_delta_seconds(raw) if has_value else None
                if seconds is None:
                    invalid.add(name)
                else:
                    values[_AGE_DIRECTIVES[name]] = seconds
            elif name in _FLAG_DIRECTIVES:
                values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=frozenset(invalid), **values)


def _as_cache_control(header: Union[CacheControl, HeaderInput]) -> CacheControl:
    if isinstance(header, CacheControl):
        return header
    return parse_cache_control(header)


def freshness_lifetime(
    response: Union[CacheControl, HeaderInput],
    *,
    shared: bool,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without either, ``expires - date`` (both in epoch
    seconds) is used.  A malformed directive that would have applied makes
    the response stale (lifetime ``0``), as do missing freshness details.
    """
    cc = _as_cache_control(response)
    if shared:
        if cc.s_maxage is not None:
            return cc.s_maxage
        if "s-maxage" in cc.invalid:
            return 0
    if cc.max_age is not None:
        return cc.max_age
    if "max-age" in cc.invalid:
        return 0
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: Optional[float] = None,
    age: Union[int, str, None] = None,
) -> int:
    """Return the stored response's current age in seconds (RFC 9111 4.2.3).

    Times are epoch seconds.  ``age`` is the ``Age`` header value; a missing
    or malformed value counts as ``0``.  Without ``date`` the apparent age
    is ``0``.
    """
    age_value = parse_delta_seconds(age) or 0
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def _may_serve_stale(cc: CacheControl, *, shared: bool, staleness: int) -> bool:
    if cc.stale_while_revalidate is None or cc.must_revalidate:
        return False
    # s-maxage implies proxy-revalidate for shared caches (RFC 9111 5.2.2.10).
    if shared and (cc.proxy_revalidate or cc.s_maxage is not None):
        return False
    return staleness <= cc.stale_while_revalidate


def decide_cache_action(
    response: Union[CacheControl, HeaderInput],
    request: Union[CacheControl, HeaderInput] = None,
    *,
    shared: bool,
    age: int,
    date: Optional[float] = None,
    expires: Optional[float] = None,
) -> CacheDecision:
    """Decide what a shared or private cache does with a response.

    ``age`` is the response's current age, as from :func:`current_age`.
    ``no-store`` takes precedence over every other directive, then
    ``private`` for shared caches, then ``no-cache``.  A fresh ``immutable``
    response is served even when the request asks for ``no-cache``.
    """
    response_cc = _as_cache_control(response)
    request_cc = _as_cache_control(request)
    lifetime = freshness_lifetime(
        response_cc, shared=shared, date=date, expires=expires
    )
    age = max(0, age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response_cc.no_store or request_cc.no_store:
        side = "response" if response_cc.no_store else "request"
        return decision("bypass", f"{side} no-store")
    if shared and response_cc.private:
        return decision("bypass", "private response in a shared cache")
    if response_cc.no_cache:
        return decision("revalidate", "response no-cache")

    fresh = lifetime > age
    if request_cc.no_cache and not (fresh and response_cc.immutable):
        return decision("revalidate", "request no-cache")
    if request_cc.max_age is not None and age > request_cc.max_age:
        return decision("revalidate", "older than request max-age")
    if fresh:
        return decision("store_fresh", "fresh")
    if _may_serve_stale(response_cc, shared=shared, staleness=age - lifetime):
        return decision("serve_stale", "within stale-while-revalidate")
    return decision("revalidate", "stale")
