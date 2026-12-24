"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record.  Directive names are matched
case-insensitively, delta-seconds may use the token or quoted-string form,
and malformed delta-seconds (negative, fractional, non-numeric or missing)
never raise: the directive is dropped and its name recorded in
:attr:`CacheControl.malformed`.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1
and 4.2.3.  ``decide`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; the response must not be stored or served from cache;
- ``revalidate``: the stored response must be validated with the origin
  before use (``no-cache``, stale, or too old for the request's
  ``max-age``);
- ``serve_stale``: stale, but within the ``stale-while-revalidate``
  window, so it may be served while revalidating in the background;
- ``store_fresh``: fresh; it may be stored and served without contacting
  the origin.

Only the Python standard library is used.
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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")
# One directive: a token name, optionally followed by a token or quoted value.
_DIRECTIVE = re.compile(
    r'\s*([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,"]*))?\s*(?:,|$)'
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Delta-second directives are ``None`` when absent or malformed; the names
    of malformed directives are listed in ``malformed`` in header order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen by :func:`decide` and the figures behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None or not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; ``None`` or ``""`` means no directives.

    Unknown directives are ignored.  When a delta-seconds directive repeats,
    the first occurrence wins (RFC 9111 section 4.2.1).
    """
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    text = header or ""
    pos = 0
    while pos < len(text):
        match = _DIRECTIVE.match(text, pos)
        if match is None:
            # Skip an unparseable fragment up to the next comma.
            comma = text.find(",", pos)
            pos = len(text) if comma == -1 else comma + 1
            continue
        pos = match.end()
        name = match.group(1).lower()
        raw = match.group(2)
        if name in _DELTA_DIRECTIVES:
            if name in deltas:
                continue
            seconds = _parse_delta_seconds(None if raw is None else _unquote(raw))
            if seconds is None:
                malformed.append(name)
            deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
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


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds the response stays fresh (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  A malformed freshness directive makes the response
    stale (lifetime 0), as the RFC encourages.
    """
    relevant = ("s-maxage", "max-age") if shared else ("max-age",)
    if any(name in response.malformed for name in relevant):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: str | int | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  ``age_value`` is the ``Age`` header;
    a missing or malformed value counts as 0.
    """
    age = age_value if isinstance(age_value, int) else None
    if isinstance(age_value, str):
        age = _parse_delta_seconds(age_value.strip())
    if age is None or age < 0:
        age = 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored ``response`` of the given ``age``.

    Rules are checked in a fixed order, so the most restrictive directive
    wins: ``no-store`` beats everything, then ``private`` in a shared cache,
    then ``no-cache``.  A fresh ``immutable`` response ignores the request's
    ``no-cache`` and ``max-age`` (RFC 8246).
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store directive present")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response requires revalidation (no-cache)")
    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request requires revalidation (no-cache)")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
