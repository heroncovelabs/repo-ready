"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861
(``stale-while-revalidate``).

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header into a :class:`CacheControl`.  Directive names are matched
case-insensitively, arguments may be tokens or quoted strings, and commas
inside quoted strings do not split directives.  The recognised directives are
``max-age``, ``s-maxage``, ``stale-while-revalidate``, ``no-cache``,
``no-store``, ``immutable``, ``private`` and ``public``; anything else is
ignored.  When a directive repeats, the first occurrence wins.  The
field-name forms ``no-cache="Set-Cookie"`` and ``private="Set-Cookie"`` are
treated as their unqualified forms, which is the more restrictive reading.

Delta-seconds arguments must be non-negative integers.  A missing, negative,
non-integer or otherwise malformed argument never raises: the directive is
treated as absent and its name is recorded in :attr:`CacheControl.invalid`.
Values above 2147483648 are clamped to it (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide` combines them into one of four
deterministic actions:

``bypass``
    The response must not be stored or served from cache: ``no-store`` on the
    request or response, or ``private`` in a shared cache.
``revalidate``
    The cache must check with the origin before use: ``no-cache``, a request
    ``max-age`` the stored response is too old for, or a stale response
    outside its ``stale-while-revalidate`` window.
``store_fresh``
    The response is fresh and may be stored and served as is.
``serve_stale``
    The response is stale but within ``stale-while-revalidate``; it may be
    served while the cache revalidates in the background.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = [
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

MAX_DELTA_SECONDS = 2147483648

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives; ``None`` means absent or invalid."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the figures that led to it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split ``header`` on commas that are not inside a quoted string."""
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


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    deltas: dict[str, Optional[int]] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, argument = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas or name in invalid:
                continue
            seconds = parse_delta_seconds(argument if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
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
        invalid=tuple(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    A shared cache uses ``s-maxage`` in preference to ``max-age``.  A
    malformed lifetime directive makes the response stale (lifetime ``0``),
    as RFC 9111 section 4.2.1 encourages, and so does having none at all.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    return response.max_age if response.max_age is not None else 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: Optional[float] = None,
    age_header: Optional[str] = None,
) -> int:
    """Return the stored response's current age in whole seconds.

    Times are seconds since any common epoch.  ``date_value`` is the
    response's ``Date`` header (defaults to ``response_time``) and
    ``age_header`` its raw ``Age`` header; a malformed ``Age`` counts as 0.
    """
    if date_value is None:
        date_value = response_time
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: Optional[str],
    request_header: Optional[str] = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a shared or private cache should treat a stored response.

    Rules apply in order: ``no-store`` (request or response) bypasses; a
    shared cache bypasses ``private`` responses; response ``no-cache``
    revalidates; request ``no-cache`` or an exceeded request ``max-age``
    revalidates unless the response is fresh and ``immutable``; a fresh
    response is stored and served; a stale response within
    ``stale-while-revalidate`` is served stale; anything else revalidates.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0, age)
    fresh = lifetime > age

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if not (fresh and response.immutable):
        if request.no_cache:
            return result(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
