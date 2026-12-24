"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively; delta-seconds values (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be non-negative integers.  Malformed or
conflicting values never raise: the directive is left unset and its name is
recorded in :attr:`CacheControl.invalid`, which makes the response stale
(RFC 9111 section 4.2.1).

``freshness_lifetime`` and ``current_age`` implement sections 4.2.1 and
4.2.3, and ``decide_cache_action`` folds everything into one of the
deterministic actions :data:`STORE_FRESH`, :data:`REVALIDATE`,
:data:`SERVE_STALE` or :data:`BYPASS` for a shared or private cache.
Only the Python standard library is used.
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
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_DIRECTIVES: frozenset[str] = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate"}
)
_FLAG_DIRECTIVES: frozenset[str] = frozenset(
    {"no-cache", "no-store", "immutable", "private", "public"}
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    Delta-seconds fields are ``None`` when absent or malformed; ``invalid``
    holds the names of directives whose values were rejected.
    """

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
    """What a cache should do with a stored response, and why."""

    action: str
    freshness_lifetime: float
    current_age: float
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
    """Return the integer for a delta-seconds value, or ``None`` if malformed."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value.isascii() or not value.isdigit():
        return None
    return int(value)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` header value.

    Unknown directives are ignored.  A delta-seconds directive that is
    negative, non-integer, missing its value, or repeated with a different
    value is reported in ``invalid`` instead of raising.
    """
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None or deltas.get(name, seconds) != seconds:
                invalid.add(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    for name in invalid:
        deltas.pop(name, None)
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


def parse_age(value: str | None) -> int | None:
    """Parse an ``Age`` header; malformed values yield ``None`` (ignored)."""
    return _parse_delta_seconds(value.strip()) if value is not None else None


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> float:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both fall back to
    ``expires - date`` (epoch seconds).  A malformed governing directive, or
    no explicit expiration at all, yields ``0`` (stale).
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return max(0.0, expires - date)
    return 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date: float | None = None,
    age: int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are epoch seconds; ``date`` defaults to ``response_time`` and a
    missing ``age`` counts as ``0``.
    """
    apparent_age = max(0.0, response_time - (response_time if date is None else date))
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: float,
    date: float | None = None,
    expires: float | None = None,
    has_authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache handles ``response`` for ``request`` at ``age``.

    Checks are applied in a fixed order so the result is deterministic:
    ``no-store`` beats everything, then shared-cache storage restrictions,
    then ``no-cache``, then freshness, then ``stale-while-revalidate``.
    """
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    fresh = lifetime > age
    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store directive present")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    if shared and has_authorization and not (response.public or response.s_maxage is not None):
        return decision(BYPASS, "authorized request without public or s-maxage")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")
    # RFC 8246: an immutable response is not revalidated while fresh.
    if fresh and response.immutable:
        return decision(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache")
    if "max-age" in request.invalid:
        return decision(REVALIDATE, "malformed request max-age")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "older than request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
