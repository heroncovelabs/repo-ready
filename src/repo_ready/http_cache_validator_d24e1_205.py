"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
quoted values are unquoted, and the first occurrence of a repeated directive
wins. Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers; malformed values are never raised as errors but
are dropped and listed in :attr:`CacheControl.invalid`.

``compute_freshness_lifetime`` and ``compute_current_age`` follow RFC 9111
sections 4.2.1 and 4.2.3, and ``decide`` combines them into one of four
deterministic actions:

- ``bypass``: the response must not be stored (``no-store`` on either side,
  or ``private`` in a shared cache);
- ``revalidate``: the stored response must be validated with the origin;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window (RFC 5861);
- ``store_fresh``: the response is fresh and can be served from cache.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)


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
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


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


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            result.append(char)
            escaped = False
        return "".join(result)
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on malformed input."""
    deltas: dict[str, int | None] = {}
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
            seconds = parse_delta_seconds(_unquote(raw_value.strip())) if has_value else None
            if seconds is None:
                invalid.append(name)
            deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as no-cache="Set-Cookie" are treated as
            # unqualified, which is the more restrictive reading.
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
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=tuple(invalid),
    )


def compute_freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: int | None = None,
    date: int | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A malformed ``s-maxage`` (shared caches) or ``max-age`` makes the response
    stale rather than falling back to a less specific source. Without any
    explicit lifetime the result is 0; no heuristic freshness is applied.
    """
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def compute_current_age(
    *,
    age_header: str | None,
    date: int | None,
    request_time: int,
    response_time: int,
    now: int,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    A missing or malformed ``Age`` header counts as 0, and a missing ``Date``
    falls back to ``response_time``.
    """
    age_value = parse_delta_seconds(age_header) or 0
    date_value = response_time if date is None else date
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    current_age: int,
    expires: int | None = None,
    date: int | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a response for a request."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = compute_freshness_lifetime(response, shared=shared, expires=expires, date=date)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, current_age)

    if response.no_store:
        return result(BYPASS, "response no-store")
    if request.no_store:
        return result(BYPASS, "request no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = lifetime > current_age
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and current_age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    if response.must_revalidate or (shared and response.proxy_revalidate):
        return result(REVALIDATE, "stale and must revalidate")
    window = response.stale_while_revalidate
    if window is not None and current_age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
