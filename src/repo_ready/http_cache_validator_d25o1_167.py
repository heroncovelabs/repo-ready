"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively, quoted values are unquoted and, as RFC 9111 section 4.2.1
recommends, the first occurrence of a repeated directive wins.  Delta-seconds
values (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers; anything else is never raised but recorded in
``CacheControl.malformed`` and left unset.  Values above 2**31 are clamped
(RFC 9111 section 1.2.2).

``compute_current_age`` implements the age calculation of RFC 9111 section
4.2.3, ``freshness_lifetime`` the lifetime selection of section 4.2.1 (shared
caches prefer ``s-maxage`` over ``max-age``) and ``decide_cache_action`` maps
a request/response pair to one of the deterministic actions
``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset({"no-cache", "no-store", "immutable", "private", "public"})


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; unset delta values are ``None``."""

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
    """Result of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as clamped delta-seconds, or ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value without ever raising."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for part in _split_directives(header or ""):
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            delta = parse_delta_seconds(_unquote(raw_value.strip()) if sep else None)
            if delta is None:
                malformed.append(name)
            else:
                deltas[name] = delta
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms such as private="Set-Cookie" are
            # treated conservatively as the unqualified directive.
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


def compute_current_age(
    *,
    age_value: int,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds per RFC 9111 section 4.2.3.

    ``age_value`` is the parsed ``Age`` header (use 0 when absent or
    malformed); the remaining arguments are POSIX timestamps.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds.

    Shared caches use ``s-maxage`` when present; otherwise ``max-age`` is
    used.  A malformed lifetime directive makes the response stale (0), as
    does the absence of any explicit lifetime.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    return response.max_age if response.max_age is not None else 0


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    current_age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle ``response`` for ``request``.

    Precedence: ``no-store`` on either side, or ``private`` in a shared
    cache, bypasses the cache.  ``no-cache`` forces revalidation, except
    that a fresh ``immutable`` response satisfies a request ``no-cache``
    (RFC 8246).  A fresh response within any request ``max-age`` limit is
    served from cache; a stale one within its ``stale-while-revalidate``
    window is served stale; everything else is revalidated.
    """
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0, current_age)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return decision(ACTION_BYPASS, "no-store")
    if shared and response.private:
        return decision(ACTION_BYPASS, "private response in shared cache")
    if response.no_cache:
        return decision(ACTION_REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if request.no_cache and not (fresh and response.immutable):
        return decision(ACTION_REVALIDATE, "request no-cache")
    if fresh:
        if request.max_age is not None and age > request.max_age and not response.immutable:
            return decision(ACTION_REVALIDATE, "request max-age exceeded")
        return decision(ACTION_STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return decision(ACTION_SERVE_STALE, "within stale-while-revalidate")
    return decision(ACTION_REVALIDATE, "stale")
