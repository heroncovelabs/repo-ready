"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, the first occurrence of a directive wins, and quoted
arguments are accepted. Age directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; anything else is
recorded in :attr:`CacheControl.malformed` instead of raising.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` combines them into one of four deterministic actions:

- ``bypass``: the response must not be stored or served from this cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window;
- ``store_fresh``: the response is fresh and may be served as is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

# A directive is everything up to the next comma that is not inside quotes.
_DIRECTIVE_RE = re.compile(r'(?:[^,"]|"(?:\\.|[^"\\])*")+')
_DIGITS_RE = re.compile(r"[0-9]+")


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
    """The action a cache should take, with the inputs that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if invalid."""
    if value is None:
        return None
    text = _unquote(value.strip())
    if not _DIGITS_RE.fullmatch(text):
        return None
    return min(int(text), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored."""
    seen: set[str] = set()
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for part in _DIRECTIVE_RE.findall(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                malformed.append(name)
            deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-qualified forms such as no-cache="Set-Cookie" are treated
            # as the unqualified directive, which is the conservative choice.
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
    """Return the response's freshness lifetime in seconds.

    A shared cache prefers ``s-maxage`` over ``max-age``. A malformed governing
    directive makes the response stale (lifetime 0), as does having neither.
    """
    has_s_maxage = response.s_maxage is not None or "s-maxage" in response.malformed
    if shared and has_s_maxage:
        return response.s_maxage or 0
    return response.max_age or 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age_header: str | None = None,
) -> int:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    Times are epoch seconds. A missing or malformed ``Age`` header counts as 0.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle ``response`` for ``request``."""
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
