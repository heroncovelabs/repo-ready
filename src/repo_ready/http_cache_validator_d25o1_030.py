"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The parser understands the directives that drive freshness decisions
(``max-age``, ``s-maxage``, ``no-cache``, ``no-store``,
``stale-while-revalidate``, ``immutable``, ``private`` and ``public``).
Directive names are matched case-insensitively. Malformed delta-seconds
values (negative, fractional, non-numeric or missing) never raise: they are
recorded in ``CacheControl.invalid`` and, for response freshness, make the
response stale as RFC 9111 section 4.2.1 recommends.
"""

from __future__ import annotations

from dataclasses import dataclass

# RFC 9111 section 1.2.2: delta-seconds beyond 2^31 are clamped to 2^31.
MAX_DELTA_SECONDS = 2**31

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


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
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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
    """Return a non-negative integer, or None when the value is malformed."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for part in _split_directives(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            # RFC 9111 section 4.2.1: with duplicates, the first occurrence wins.
            if name in deltas or name in invalid:
                continue
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                invalid.add(name)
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
        invalid=frozenset(invalid),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``. A malformed value for
    the governing directive yields a lifetime of 0, i.e. the response is stale.
    """
    if shared and (response.s_maxage is not None or "s-maxage" in response.invalid):
        return response.s_maxage or 0
    return response.max_age or 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_header: str | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch. A missing ``date_value`` is taken to be
    ``response_time``; a malformed ``Age`` header is ignored.
    """
    age_value = _parse_delta_seconds(age_header.strip() if age_header else None) or 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_header: str | None,
    age: int,
    *,
    request_header: str | None = None,
    shared: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age.

    Precedence: ``no-store`` (request or response) and ``private`` in a shared
    cache bypass the cache; response ``no-cache`` always revalidates; a fresh
    response is served unless the request demands revalidation (``immutable``
    responses ignore request ``no-cache`` while fresh); a stale response is
    served within its ``stale-while-revalidate`` window and revalidated after.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store")
    if shared and response.private:
        return decision(BYPASS, "private response in shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")

    if age < lifetime:
        if request.no_cache and not response.immutable:
            return decision(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return decision(REVALIDATE, "request max-age exceeded")
        return decision(STORE_FRESH, "fresh")

    stale_window = response.stale_while_revalidate or 0
    # RFC 5861: a response may be served while stale by up to the window.
    if stale_window and not request.no_cache and age <= lifetime + stale_window:
        return decision(SERVE_STALE, "within stale-while-revalidate")
    return decision(REVALIDATE, "stale")
