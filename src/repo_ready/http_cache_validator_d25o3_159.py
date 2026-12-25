"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The parser understands the directives that drive a basic cache decision
(``max-age``, ``s-maxage``, ``no-cache``, ``no-store``,
``stale-while-revalidate``, ``immutable``, ``private`` and ``public``).
Directive names are matched case-insensitively. Age directives whose value is
not a non-negative integer are recorded as malformed instead of raising, and a
malformed freshness directive makes the response stale (RFC 9111 §4.2.1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

# RFC 9111 §1.2.2: delta-seconds beyond this value are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_SECONDS = re.compile(r"[0-9]+")
_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


class CacheAction(str, Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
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
    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer for ``value`` or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control field value.

    When a directive appears more than once, the first occurrence wins.
    """
    seconds: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for directive in _split_directives(header or ""):
        name, has_value, value = directive.partition("=")
        name = name.strip().lower()
        if name in _SECONDS_DIRECTIVES:
            if name in seconds:
                continue
            parsed = parse_delta_seconds(value) if has_value else None
            seconds[name] = parsed
            if parsed is None:
                malformed.append(name)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=seconds.get("max-age"),
        s_maxage=seconds.get("s-maxage"),
        stale_while_revalidate=seconds.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 §4.2.1).

    ``s-maxage`` overrides ``max-age`` for shared caches only. A malformed
    governing directive, or no explicit lifetime, yields 0 (stale).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 §4.2.3).

    Times are seconds since the epoch. A missing or malformed Age header
    counts as 0.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date_value) if date_value is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose a deterministic cache action for a stored response."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        # RFC 8246: immutable responses are not revalidated while fresh.
        return result(CacheAction.STORE_FRESH, "fresh immutable")
    if request.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
