"""Parse ``Cache-Control`` headers and decide how a cache should act (RFC 9111).

:func:`parse_cache_control` turns a request or response ``Cache-Control``
header into a :class:`CacheControl` record.  Directive names are matched
case-insensitively; arguments may be tokens or quoted strings, and commas
inside quoted strings (``no-cache="Set-Cookie, Vary"``) do not split
directives.

Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must carry a non-negative integer.  Missing,
negative, fractional or repeated values never raise: the directive is left
unset and its name is recorded in :attr:`CacheControl.invalid`.  Following
RFC 9111 section 4.2.1, a response whose governing freshness directive is
invalid is treated as stale.  Values beyond 2**31 are clamped to it
(RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3.  :func:`decide` combines them into one of four actions using
these rules, checked in order:

1. ``bypass``: ``no-store`` on the request or response, or a ``private``
   response offered to a shared cache.
2. ``store_fresh``: the response is fresh and ``immutable``; request
   ``no-cache`` and ``max-age`` are not honoured (RFC 8246).
3. ``revalidate``: ``no-cache`` on the request or response.
4. ``store_fresh``: the response is fresh and no older than a request
   ``max-age``; otherwise ``revalidate``.
5. ``serve_stale``: the response is stale but still inside its
   ``stale-while-revalidate`` window (RFC 5861); otherwise ``revalidate``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

CacheAction = Literal["store_fresh", "revalidate", "serve_stale", "bypass"]

MAX_DELTA_SECONDS = 2**31

_DIRECTIVE_RE = re.compile(
    r"""\s*(?P<name>[^\s,=]+)\s*
        (?:=\s*(?:"(?P<quoted>(?:[^"\\]|\\.)*)"|(?P<token>[^\s,]*)))?
        \s*(?:,|$)""",
    re.VERBOSE,
)
_DELTA_SECONDS_RE = re.compile(r"\d+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that led to it."""

    action: CacheAction
    reason: str
    freshness_lifetime: int
    current_age: int


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as clamped delta-seconds, or ``None`` if malformed."""
    if value is None or not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` yields no directives."""
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    pos = 0
    text = (header or "").strip()
    while pos < len(text):
        match = _DIRECTIVE_RE.match(text, pos)
        if match is None:
            # Skip an unparseable fragment up to the next comma.
            comma = text.find(",", pos)
            pos = len(text) if comma == -1 else comma + 1
            continue
        pos = match.end()
        name = match.group("name").lower()
        value = match.group("quoted")
        if value is None:
            value = match.group("token")
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None or name in deltas:
                invalid.add(name)
            deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=None if "max-age" in invalid else deltas.get("max-age"),
        s_maxage=None if "s-maxage" in invalid else deltas.get("s-maxage"),
        stale_while_revalidate=(
            None if "stale-while-revalidate" in invalid else deltas.get("stale-while-revalidate")
        ),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=frozenset(invalid),
    )


def parse_age(header: str | None) -> int:
    """Parse an ``Age`` header; malformed values are ignored and count as 0."""
    seconds = _parse_delta_seconds(header.strip() if header is not None else None)
    return 0 if seconds is None else seconds


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    Shared caches prefer ``s-maxage`` over ``max-age``.  An invalid governing
    directive, or the absence of both, gives a lifetime of 0 (stale).
    """
    if shared and (response.s_maxage is not None or "s-maxage" in response.invalid):
        return response.s_maxage or 0
    return response.max_age or 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int = 0,
) -> int:
    """Compute the current age in seconds per RFC 9111 section 4.2.3.

    Times are POSIX timestamps.  ``date_value`` is the response ``Date``
    header (``response_time`` is assumed when absent) and ``age_value`` the
    parsed ``Age`` header.
    """
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = age < lifetime

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result("bypass", "no-store")
    if shared and response.private:
        return result("bypass", "private response in shared cache")
    if fresh and response.immutable:
        return result("store_fresh", "fresh immutable response")
    if response.no_cache or request.no_cache:
        return result("revalidate", "no-cache")
    if fresh:
        if request.max_age is not None and age > request.max_age:
            return result("revalidate", "older than request max-age")
        return result("store_fresh", "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result("serve_stale", "within stale-while-revalidate window")
    return result("revalidate", "stale")
