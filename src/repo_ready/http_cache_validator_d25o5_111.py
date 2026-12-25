"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` record.  Directive names are matched
case-insensitively; delta-seconds values (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers.  Malformed values
are never raised as errors: the directive is recorded in ``malformed`` and its
value is left unset.  Per RFC 9111 section 4.2.1, a response whose freshness
directive is malformed is treated as stale.

``current_age`` implements the age calculation of RFC 9111 section 4.2.3 and
``freshness_lifetime`` the explicit lifetime of section 4.2.1.  ``decide``
combines them into one of four deterministic actions for a shared or private
cache: ``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of ``decide``: the action plus the figures that produced it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as non-negative integer seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return int(value)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored."""
    values: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    for item in _split_directives(header or ""):
        name, sep, raw = item.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw) if sep else None
            if seconds is None and name not in malformed:
                malformed.append(name)
            values.setdefault(name, seconds)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        malformed=tuple(malformed),
    )


def _split_directives(header: str) -> list[str]:
    """Split on commas outside quoted strings, e.g. ``private="a, b"``."""
    items: list[str] = []
    current: list[str] = []
    quoted = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            items.append("".join(current))
            current = []
            continue
        current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Explicit freshness lifetime in seconds; 0 when absent or malformed.

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  A malformed directive that would apply makes the
    response stale rather than falling back to another directive.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: str | None = None,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3.

    Times are integer epoch seconds.  ``age_value`` is the raw ``Age`` header;
    a malformed value is ignored (treated as 0).
    """
    age = parse_delta_seconds(age_value) or 0
    apparent_age = max(0, response_time - date_value) if date_value is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored response of ``age`` seconds."""
    if age < 0:
        raise ValueError("age must be non-negative")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared)
    fresh = age < lifetime

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache and not (response.immutable and fresh):
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if "max-age" in request.malformed:
        return result(REVALIDATE, "malformed request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    # s-maxage implies proxy-revalidate for shared caches (RFC 9111 5.2.2.10).
    no_stale = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    swr = response.stale_while_revalidate
    if swr is not None and not no_stale and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
