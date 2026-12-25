"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, both token and quoted-string arguments are accepted, and
the first occurrence of a repeated directive wins. Age directives
(``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be non-negative
integers; anything else is ignored and its name recorded in ``malformed``
rather than raising.

``evaluate_cache`` combines the parsed headers with the response's current
age (see ``current_age``, RFC 9111 section 4.2.3) and picks one action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by
  a shared cache;
- ``revalidate``: ``no-cache`` on either side, a malformed ``max-age`` or
  ``s-maxage`` that would govern freshness, a request ``max-age`` the
  response is older than, or a stale response outside its
  ``stale-while-revalidate`` window;
- ``serve_stale``: stale, but within the ``stale-while-revalidate`` window;
- ``store_fresh``: the response is fresh and can be served from the cache.

Only the Python standard library is used and no clock is read, so identical
inputs always yield identical decisions.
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
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than this are clamped to it.
_MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen for a cached response and why."""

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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` if it is not 1*DIGIT."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value."""
    ages: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(raw_value.strip() if sep else None)
            if seconds is None:
                malformed.append(name)
            else:
                ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. private="Set-Cookie") are treated
            # conservatively as the unqualified directive.
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds (0 if none).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage`` entirely.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: float = 0,
) -> int:
    """Compute a response's current age per RFC 9111 section 4.2.3.

    All times are seconds on the same clock; ``age_value`` is the response's
    ``Age`` header. The result is never negative.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = max(0.0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def evaluate_cache(
    response: CacheControl,
    *,
    age: int,
    shared: bool,
    request: CacheControl | None = None,
) -> CacheDecision:
    """Decide what a cache should do with a stored response of ``age`` seconds."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0, age)

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decide(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decide(BYPASS, "private response cannot be stored by a shared cache")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache requires revalidation")
    s_maxage_governs = shared and response.s_maxage is not None
    if shared and "s-maxage" in response.malformed:
        return decide(REVALIDATE, "malformed s-maxage makes the response stale")
    if not s_maxage_governs and "max-age" in response.malformed:
        return decide(REVALIDATE, "malformed max-age makes the response stale")

    fresh = age < lifetime
    if fresh and response.immutable:
        return decide(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache requires revalidation")
    if request.max_age is not None and age > request.max_age:
        return decide(REVALIDATE, "response is older than request max-age")
    if fresh:
        return decide(STORE_FRESH, "response is fresh")
    # s-maxage carries proxy-revalidate semantics for shared caches
    # (RFC 9111 section 5.2.2.10), so stale content may not be served.
    if s_maxage_governs:
        return decide(REVALIDATE, "stale response with s-maxage must be revalidated")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return decide(SERVE_STALE, "within stale-while-revalidate window")
    return decide(REVALIDATE, "response is stale")
