"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively; malformed delta-seconds values (negative, non-integer or
missing) are dropped and reported in ``CacheControl.errors`` instead of
raising. ``freshness_lifetime``, ``current_age`` and ``decide`` then implement
the RFC 9111 section 4.2 calculations and map them onto one of four
deterministic actions for a shared or private cache.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than 2**31 are clamped.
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
    """Parsed ``Cache-Control`` directives relevant to freshness decisions."""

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
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take and a short reason for it."""

    action: str
    reason: str
    freshness_lifetime: int
    age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if malformed.

    Surrounding whitespace and a single pair of double quotes are tolerated;
    anything other than ASCII digits is rejected. Values are clamped to
    :data:`MAX_DELTA_SECONDS`.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split a header on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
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
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored. When a delta-seconds directive appears more
    than once, the first valid occurrence wins (RFC 9111 section 4.2.1).
    """
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    errors: list[str] = []
    for item in _split_directives(header or ""):
        name, sep, raw_value = item.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value if sep else None)
            if seconds is None:
                errors.append(f"malformed {name}: {item!r}")
            else:
                deltas.setdefault(name, seconds)
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. private="Set-Cookie") are treated as
            # applying to the whole response, which is the conservative choice.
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
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response's freshness lifetime in seconds.

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. Without explicit freshness information the lifetime is 0.
    """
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
    age_value: str | int | None = None,
) -> int:
    """Compute a stored response's current age per RFC 9111 section 4.2.3.

    Times are integer seconds on a common clock. ``age_value`` is the raw
    ``Age`` header; malformed values are treated as absent (0).
    """
    if isinstance(age_value, int):
        age = max(0, age_value)
    else:
        age = parse_delta_seconds(age_value) or 0
    apparent_age = max(0, response_time - date_value) if date_value is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age.

    Precedence: ``no-store`` (request or response) and ``private`` in a shared
    cache bypass the cache; ``no-cache`` forces revalidation; a fresh response
    is served from cache (``immutable`` responses ignore request-side
    revalidation hints while fresh); a stale response within its
    ``stale-while-revalidate`` window is served stale unless revalidation is
    mandatory; anything else is revalidated.
    """
    request = request or CacheControl()
    age = max(0, age)
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    must_revalidate = response.must_revalidate or (shared and response.proxy_revalidate)
    window = response.stale_while_revalidate
    if window is not None and not must_revalidate and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
