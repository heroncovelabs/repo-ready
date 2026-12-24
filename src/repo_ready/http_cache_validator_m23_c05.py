"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` value. Directive names are matched
case-insensitively; values may use the token or quoted-string form, and
commas inside quoted strings (``private="Set-Cookie, X-Id"``) do not split
directives. When a directive repeats, its first occurrence wins.

Delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers. Missing,
negative or non-integer values never raise: the directive is left unset and
its name is listed in ``CacheControl.malformed``. Values above 2**31 are
capped as recommended by RFC 9111 section 1.2.2.

``freshness_lifetime`` follows RFC 9111 section 4.2.1 (``s-maxage`` for
shared caches, then ``max-age``, then ``Expires - Date``; no heuristics).
A malformed directive that would supply the lifetime makes the response
stale (lifetime 0), as section 4.2.1 encourages. ``current_age`` implements
the calculation of section 4.2.3.

``decide`` maps a response (and optional request) to one of the actions
``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``. Qualified
``private`` and ``no-cache`` forms are handled conservatively, as if
unqualified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

_DELTA_SECONDS_MAX = 2**31
_DELTA_SECONDS = re.compile(r"[0-9]+")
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
}


@dataclass(frozen=True)
class CacheControl:
    """Recognised directives of one Cache-Control header."""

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
    """Outcome of ``decide``; ages and lifetimes are in seconds."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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
    return parts


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), _DELTA_SECONDS_MAX)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    fields: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for part in _split_directives(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(raw_value.strip() if sep else None)
            if seconds is None:
                malformed.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, malformed=tuple(malformed))


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header value; ``None`` when missing or malformed."""
    return _parse_delta_seconds(value.strip() if value is not None else None)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    ``expires`` and ``date`` are the parsed header times in epoch seconds.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.malformed:
        return 0
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int = 0,
) -> int:
    """Return the response's current age in seconds (RFC 9111 4.2.3)."""
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    age: int,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored response of the given ``age``."""
    if age < 0:
        raise ValueError("age must be non-negative")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")

    if lifetime > age:
        too_old = request.max_age is not None and age > request.max_age
        if too_old and not response.immutable:
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")

    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
