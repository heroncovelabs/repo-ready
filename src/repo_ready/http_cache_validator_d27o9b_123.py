"""Parse HTTP ``Cache-Control`` headers and decide what a cache should do.

Pure standard library, following RFC 9111 (HTTP Caching) and RFC 5861 /
RFC 8246 for ``stale-while-revalidate`` and ``immutable``.

:func:`parse_cache_control` reads a request or response ``Cache-Control``
header into a :class:`CacheControl`.  Directive names are case-insensitive,
values may be quoted, and commas inside quoted values (``no-cache="a, b"``)
do not split directives.  When a directive repeats, the first occurrence
wins.  The delta-seconds directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers; any other value
leaves the directive unset and records its name in
:attr:`CacheControl.invalid` instead of raising.  Values beyond 2**31 are
capped at 2**31 as RFC 9111 section 1.2.2 allows.

:func:`freshness_lifetime` and :func:`current_age` implement RFC 9111
sections 4.2.1 and 4.2.3.  :func:`decide` combines them into one of four
actions, checked in this order:

``bypass``
    ``no-store`` on the request or response, or a ``private`` response
    seen by a shared cache.  ``no-store`` takes precedence over every other
    directive.
``revalidate``
    The response carries ``no-cache``, the request carries ``no-cache``
    (unless the response is fresh and ``immutable``), the request's
    ``max-age`` is below the current age, or the response is stale beyond
    its ``stale-while-revalidate`` window.
``store_fresh``
    The response is fresh: its current age is below its freshness
    lifetime.
``serve_stale``
    The response is stale but within its ``stale-while-revalidate`` window,
    so it may be served while a background revalidation runs.

A malformed freshness directive (``max-age`` or, for shared caches,
``s-maxage``) makes the response stale, as RFC 9111 section 4.2.1
encourages; a malformed ``stale-while-revalidate`` is ignored.
"""

from __future__ import annotations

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
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_SECONDS_CAP = 2**31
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
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take for a stored response."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` when it is malformed."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _DELTA_SECONDS_CAP)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value into a :class:`CacheControl`."""
    if not header:
        return CacheControl()
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(raw_value.strip() if sep else None)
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

    A shared cache prefers ``s-maxage`` over ``max-age``.  A response with no
    usable lifetime, or with a malformed one, has a lifetime of zero.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int = 0,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    Times are POSIX timestamps: when the request was sent, when the response
    arrived, the present, and the response's ``Date`` header.  ``age_value``
    is the response's ``Age`` header; a negative value is treated as zero.
    """
    apparent_age = max(0.0, response_time - date_value) if date_value is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of ``age`` seconds."""
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = age < lifetime

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "current age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "stale within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
