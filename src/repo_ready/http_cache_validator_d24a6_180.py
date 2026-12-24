"""Parse ``Cache-Control`` headers and decide cache actions per RFC 9111.

Parsing
-------
:func:`parse_cache_control` understands ``max-age``, ``s-maxage``,
``no-cache``, ``no-store``, ``stale-while-revalidate`` (RFC 5861),
``immutable`` (RFC 8246), ``private`` and ``public``.  Directive names are
matched case-insensitively, arguments may be tokens or quoted strings, and
unknown directives are ignored.  When a directive repeats, the first
occurrence wins.  The qualified forms ``private="field"`` and
``no-cache="field"`` are treated like their unqualified forms, which RFC 9111
allows and is the more conservative choice.

Age arguments must be RFC 9111 ``delta-seconds`` (one or more ASCII digits).
Negative, fractional, empty or otherwise non-integer values never raise:
the directive name is recorded in :attr:`CacheControl.malformed` and its
value is left as ``None``.  Values above ``MAX_DELTA_SECONDS`` are capped.

Decisions
---------
:func:`decide` combines a request and a response header with the response's
current age (see :func:`current_age`) and returns one of ``ACTIONS``:

1. ``bypass`` -- ``no-store`` on either side, or ``private`` in a shared cache.
2. ``revalidate`` -- ``no-cache`` on either side.
3. ``store_fresh`` -- the response is fresh and satisfies any request
   ``max-age``; fresh ``immutable`` responses ignore request ``max-age``.
4. ``serve_stale`` -- stale, but within the ``stale-while-revalidate`` window.
5. ``revalidate`` -- otherwise.

A malformed ``max-age`` or ``s-maxage`` on the response makes it stale
(RFC 9111 section 4.2.1); malformed request directives are ignored.  Only
the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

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
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: caches must cap larger delta-seconds at 2**31.
MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the inputs that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list:
    """Split ``header`` on commas that are not inside a quoted string."""
    parts = []
    current = []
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
    return parts


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    fields = {}
    malformed = []
    seen = set()
    for part in _split_directives(header or ""):
        name, has_value, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if has_value else None
            if seconds is None:
                malformed.append(name)
            else:
                fields[name.replace("-", "_")] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[name.replace("-", "_")] = True
    return CacheControl(malformed=tuple(malformed), **fields)


def freshness_lifetime(response: CacheControl, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  A malformed governing directive, or no explicit
    lifetime at all, yields ``0`` (no heuristic freshness is applied).
    """
    if shared and (response.s_maxage is not None or "s-maxage" in response.malformed):
        return response.s_maxage or 0
    return response.max_age or 0


def current_age(
    age_header: Optional[str],
    date_value: int,
    request_time: int,
    response_time: int,
    now: int,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  A missing or malformed ``Age`` header
    counts as ``0``.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, corrected_initial_age + resident_time)


def decide(
    request_header: Optional[str],
    response_header: Optional[str],
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of ``age`` seconds."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if request.no_cache or response.no_cache:
        return result(REVALIDATE, "no-cache")
    if age < lifetime:
        if response.immutable:
            return result(STORE_FRESH, "fresh immutable response")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh response")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale response")
