"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are case-insensitive, quoted
values are unquoted, and the first occurrence of a repeated directive wins
(RFC 9111 section 4.2.1).  Delta-seconds values that are negative,
non-integer or empty are never raised as errors: the directive is recorded in
``CacheControl.invalid`` and treated as absent, except that an invalid
freshness directive makes the response stale, as RFC 9111 recommends.

``decide`` combines the parsed headers with the response's current age (see
``current_age``, RFC 9111 section 4.2.3) and returns one of:

- ``bypass``: the response must not be stored or served from cache
  (``no-store`` on either side, or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background (RFC 5861);
- ``store_fresh``: the response is fresh and may be stored and served.

Qualified ``private="..."`` and ``no-cache="..."`` forms are treated as their
unqualified (stricter) forms, which RFC 9111 permits.  Only the Python
standard library is used and every function is pure, so identical inputs
always yield identical decisions.
"""

from __future__ import annotations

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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are capped to 2^31.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means the directive is absent."""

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
    """The action a cache should take, with the figures that justify it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = escaped = False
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for part in _split_directives(header or ""):
        name, has_value, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if has_value else None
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


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``; then ``max-age``; then ``Expires``
    minus ``Date`` (both as epoch seconds).  An invalid directive at the
    deciding step makes the response stale (lifetime 0).
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_value: int = 0,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3.

    Times are epoch seconds: when the request was sent, when the response
    arrived, the present, and the response ``Date`` (defaults to
    ``response_time``).  ``age_value`` is the parsed ``Age`` header.
    """
    if date is None:
        date = response_time
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide(
    response: CacheControl,
    age: int,
    *,
    shared: bool,
    request: CacheControl | None = None,
    date: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache should do with ``response``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires revalidation")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires revalidation")
    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if "max-age" in request.invalid:
        return result(REVALIDATE, "invalid request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
