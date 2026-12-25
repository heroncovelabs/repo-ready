"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`. Directive names are matched case-insensitively,
quoted and unquoted arguments are both accepted, and only the first occurrence
of a repeated directive is used (RFC 9111 section 4.2.1).

Malformed delta-seconds arguments (negative, non-integer or missing) never
raise: the directive value is left as ``None`` and its name is recorded in
``CacheControl.malformed``. A response with malformed freshness information is
treated as stale, as RFC 9111 section 4.2.1 encourages.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide`` folds them into one of four actions:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``revalidate``: ``no-cache``, a request limit not met, or a stale response
  that may not be served stale;
- ``serve_stale``: stale, but within the ``stale-while-revalidate`` window;
- ``store_fresh``: the stored response is fresh and may be served as-is.

Only the Python standard library is used and every function is pure, so
identical inputs always yield identical decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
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

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped here.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "min-fresh", "max-stale"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "private",
        "public",
        "immutable",
        "must-revalidate",
        "proxy-revalidate",
    }
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    min_fresh: int | None = None
    max_stale: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    malformed: tuple[str, ...] = ()


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not text or not text.isascii() or not text.isdigit():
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
    """Parse a request or response Cache-Control header value."""
    values: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, argument = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            delta = parse_delta_seconds(argument if sep else None)
            # max-stale may legitimately appear without an argument.
            if delta is None and name == "max-stale" and not sep:
                delta = MAX_DELTA_SECONDS
            if delta is None:
                malformed.append(name)
            values[name] = delta
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        min_fresh=values.get("min-fresh"),
        max_stale=values.get("max-stale"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` wins in shared caches, then ``max-age``, then ``expires`` minus
    ``date`` (both epoch seconds). Malformed freshness directives yield ``0``.
    """
    if "max-age" in response.malformed or (shared and "s-maxage" in response.malformed):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age_value: int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are epoch seconds; ``age_value`` is the parsed ``Age`` header, where
    ``None`` (absent or malformed) counts as ``0``.
    """
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: float,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> str:
    """Return the cache action for a stored ``response`` of the given ``age``."""
    if request.no_store or response.no_store or (shared and response.private):
        return BYPASS
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    fresh = age < lifetime
    if response.no_cache:
        return REVALIDATE
    # RFC 8246: a fresh immutable response need not be revalidated on reload.
    if request.no_cache and not (fresh and response.immutable):
        return REVALIDATE
    if request.max_age is not None and age > request.max_age:
        return REVALIDATE
    if request.min_fresh is not None and lifetime - age < request.min_fresh:
        return REVALIDATE
    if fresh:
        return STORE_FRESH
    if response.must_revalidate or (shared and response.proxy_revalidate):
        return REVALIDATE
    staleness = age - lifetime
    if request.max_stale is not None and staleness <= request.max_stale:
        return SERVE_STALE
    window = response.stale_while_revalidate
    if window is not None and staleness < window:
        return SERVE_STALE
    return REVALIDATE
