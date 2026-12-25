"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
quoted arguments (``no-cache="Set-Cookie"``) never split the header.

Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers. A negative,
non-integer or missing argument never raises: the directive is recorded in
``CacheControl.malformed`` and its value is left as ``None``. Values past
2**31 are capped at 2147483648 as RFC 9111 section 1.2.2 recommends.

``decide_cache_action`` combines both headers with the response age and
returns one of four actions, checked in this order:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by
  a shared cache;
- ``revalidate``: response ``no-cache``, a malformed freshness directive
  (the response is treated as stale), a request ``no-cache`` or request
  ``max-age`` the age exceeds (unless the response is fresh and
  ``immutable``), or a stale response outside its stale-while-revalidate
  window;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window;
- ``store_fresh``: the response is fresh and may be served from cache.

Only the Python standard library is used and every function is pure, so
identical inputs always yield identical decisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_DELTA_SECONDS_CAP = 2**31

_DELTA_DIRECTIVES: frozenset[str] = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES: frozenset[str] = frozenset({"no-cache", "no-store", "immutable", "private", "public"})

# One directive: a token name, optionally followed by "=" and a token or
# quoted-string argument. Commas inside quotes do not end the directive.
_DIRECTIVE_RE = re.compile(r'\s*([^\s=,]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^,]*))?\s*(?:,|$)')


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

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
    """The chosen cache action and the figures it was based on."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not text.isascii() or not text.isdigit():
        return None
    return min(int(text), _DELTA_SECONDS_CAP)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for match in _DIRECTIVE_RE.finditer(header or ""):
        name = match.group(1).lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            value = parse_delta_seconds(match.group(2))
            if value is None:
                malformed.append(name)
            deltas[name] = value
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


def _has_malformed_freshness(response: CacheControl, shared: bool) -> bool:
    relevant = {"max-age", "s-maxage"} if shared else {"max-age"}
    return any(name in relevant for name in response.malformed)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``; then ``max-age``; then
    ``expires - date`` when both epoch timestamps are given. A malformed
    freshness directive, or no usable source at all, yields ``0`` (stale).
    """
    if _has_malformed_freshness(response, shared):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    date: int,
    request_time: int,
    response_time: int,
    now: int,
    age: int = 0,
) -> int:
    """Return the response's current age in seconds (RFC 9111 section 4.2.3).

    ``date``, ``request_time``, ``response_time`` and ``now`` are epoch
    seconds; ``age`` is the received ``Age`` header value.
    """
    apparent_age = max(0, response_time - date)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = max(0, age) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    age: int,
    expires: int | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored response of current ``age``."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action=action, reason=reason, freshness_lifetime=lifetime, current_age=age)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decision(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires revalidation")
    if _has_malformed_freshness(response, shared):
        return decision(REVALIDATE, "malformed freshness directive; treated as stale")

    fresh = age < lifetime
    if fresh and response.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")

    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision(SERVE_STALE, "stale within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
